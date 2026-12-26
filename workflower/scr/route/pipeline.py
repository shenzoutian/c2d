"""Six-module orchestration. Source figures and training workspaces are read-only."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading

from .contracts.masks import index_mask_keys
from .io import save_json,sha256
from .association import associate
from .scope import apply_scope
from .publication import publish
from .timing import timed


def _record_geometry(index, mask_root, output, timings, geometry=None, **context):
    """Persist the single geometry record as soon as Mask measurement finishes."""
    from scr.cv_measure import extract_geometry, public_evidence
    if geometry is None:
        with timed(timings,'cv_geometry',**context):
            geometry=extract_geometry(index,mask_root)
    save_json(output/'geometry.json',public_evidence(geometry))
    return geometry


def measure_artifacts(index, mask_root, semantic, bindings, output, *, geometry=None, timings=None,
                      allow_declared_inverted_axes=False):
    from scr.route.contracts.semantic import validate
    validate('semantic_record',semantic)
    output = Path(output)
    timings=[] if timings is None else timings
    geometry = _record_geometry(index,mask_root,output,timings,geometry)
    return _measure_geometry(index,mask_root,semantic,bindings,output,geometry,timings,
        allow_declared_inverted_axes=allow_declared_inverted_axes)


def _measure_geometry(index, mask_root, semantic, bindings, output, evidence, timings, *,
                      allow_declared_inverted_axes=False, bar_tip_overrides=None):
    from scr.cv_measure import measure
    with timed(timings,'identity_validation'):
        associations = associate(index,mask_root,semantic,bindings,geometry=evidence)
    with timed(timings,'cv_measurement'):
        measurement = measure(evidence,semantic,associations,
                              allow_declared_inverted_axes=allow_declared_inverted_axes,
                              bar_tip_overrides=bar_tip_overrides)
    from ISeg.ISeg_f2d.storage import Archive
    from scr.cv_measure.geometry.support import union_support
    masks = {}
    archive = Archive(mask_root,index)
    try:
        for component in measurement['components']:
            records = [d for d in index['parents'] if d['parent_id']==component['group_id'] and d['kind']==component['kind']]
            child_ids={c['child_id'] for c in component['geometry']['children']}
            children = [c for c in records[0]['children'] if c['child_id'] in child_ids]
            component['mask_keys'] = [key for child in children for key in index_mask_keys(child)]
            # Fractional coverage is nonzero support. Retain a compact native
            # crop per child, not one full canvas per independently measured point.
            masks[component['instance_id']] = union_support(
                (archive[child['visible_mask'] if child.get('geometry_semantics') == 'native_bar_coarse_body'
                         else child['geometry_mask']] for child in children),index['shape'])
    finally:
        archive.close()
    with timed(timings,'publication'):
        result = publish(measurement,semantic,associations,scope=index.get('physical_scope'),masks=masks,
            axis_inventory=evidence.get('axes',[]),coordinate_evidence=measurement.get('coordinate_evidence'))
    result['model_provenance'] = index.get('provenance',{})
    save_json(output/'associations.json',associations)
    save_json(output/'measurement.json',result)
    return result


class Pipeline:
    def __init__(self, *, vlm, predictor, measure_options=None, detector_factory=None, crop_options=None):
        self.vlm,self.predictor = vlm,predictor
        self.measure_options = measure_options or {}
        self.detector_factory = detector_factory
        self.detector = None
        self.crop_options = crop_options or {}
        self._iseg_lock = threading.Lock()
        self._local = threading.local()

    def _current_timings(self):
        t = getattr(self._local, 'timings', None)
        return self.timings if t is None else t

    def _predict_masks(self,view,folder,timings=None):
        t = self._current_timings() if timings is None else timings
        folder.mkdir(parents=True,exist_ok=True)
        with timed(t,'iseg',view_id=view['view_id']):
            with self._iseg_lock:
                index=self.predictor.predict(view['image_path'],folder/'raw_masks',sample_id=view['view_id'])
        with timed(t,'mask_scope',view_id=view['view_id']):
            scoped=apply_scope(index,folder/'raw_masks',view['valid_mask_path'],folder/'masks')
        save_json(folder/'mask_index.json',scoped)
        return scoped

    def _mask_branch(self, view, source, folder, chart_type, scoped, timings=None):
        t = self._current_timings() if timings is None else timings
        from .legend_binding import observe_legend_entries,bind_legend_entries
        from .semantic_graph import build_semantic_record
        measurement_dir = folder/'measurement'
        max_workers = int(self.measure_options.get('max_vlm_workers', 1))
        fast_audit = bool(self.measure_options.get('fast_tick_audit', False))
        allow_inv = bool(self.measure_options.get('allow_declared_inverted_axes', False))
        enable_tip = bool(self.measure_options.get('enable_bar_tip_fallback', False))
        upscale_small = bool(self.measure_options.get('upscale_small_vlm_read', False))
        geometry = _record_geometry(scoped,folder/'masks',measurement_dir,t,view_id=view['view_id'])

        def _do_legend(lt):
            with timed(lt,'legend_observation',view_id=view['view_id']):
                return observe_legend_entries(scoped,folder/'masks',view['image_path'],folder/'legend_binding',
                                              self.vlm,max_vlm_workers=max_workers)

        def _do_coordinate(ct):
            with timed(ct,'vlm_coordinate',view_id=view['view_id']):
                from .axis_view import read_coordinates
                try:
                    return read_coordinates(self.vlm,view['image_path'],geometry,chart_type['chart_type'],folder,
                        images_id=source.name,image_son_id=view['image_son_id'],
                        max_vlm_workers=max_workers,fast_tick_audit=fast_audit,
                        allow_declared_inverted_axes=allow_inv,
                        upscale_small_vlm_read=upscale_small)
                except Exception as exc:
                    # Physical children and their geometry survive missing coordinate text.
                    save_json(folder/'coordinate_error.json',dict(error=f'{type(exc).__name__}: {exc}'))
                    return dict(coordinate=dict(axes=[],systems=[],complete=False,issues=[]))

        def _do_bar_tips(bt):
            if not enable_tip:
                return None
            from .bar_tip_values import observe_bar_tip_values
            with timed(bt,'bar_tip_observation',view_id=view['view_id']):
                overrides, _tip_receipt = observe_bar_tip_values(
                    self.vlm, view['image_path'], geometry, None, folder,
                    max_vlm_workers=max(1, max_workers // 2),
                )
                return overrides

        if max_workers > 1:
            t_leg, t_coord, t_tip = [], [], []
            with ThreadPoolExecutor(max_workers=3) as pool:
                f_leg = pool.submit(_do_legend, t_leg)
                f_coord = pool.submit(_do_coordinate, t_coord)
                f_tip = pool.submit(_do_bar_tips, t_tip)
                observations = f_leg.result()
                coordinate = f_coord.result()
                bar_tip_overrides = f_tip.result()
            t.extend(t_leg)
            t.extend(t_coord)
            t.extend(t_tip)
        else:
            observations = _do_legend(t)
            coordinate = _do_coordinate(t)
            bar_tip_overrides = _do_bar_tips(t)
        with timed(t,'host_graph',view_id=view['view_id']):
            semantic=build_semantic_record(scoped,observations['legend_items'],chart_type['chart_type'],coordinate['coordinate'],
                images_id=source.name,image_son_id=view['image_son_id'],geometry=geometry)
            save_json(folder/'semantic.json',semantic)
            bindings=bind_legend_entries(scoped,folder/'masks',observations,semantic,folder/'legend_binding')
            save_json(folder/'bindings.json',bindings)
        measured=_measure_geometry(scoped,folder/'masks',semantic,bindings,measurement_dir,geometry,
            t,allow_declared_inverted_axes=allow_inv,bar_tip_overrides=bar_tip_overrides)
        return dict(branch='mask',status=measured['status'],measurement=measured,
            input_contract='original_rgb_native_iseg_series',mask_index=str(folder/'mask_index.json'),semantic=semantic)

    def _view(self, view, source, folder):
        t = self._current_timings()
        entry = dict(view_id=view['view_id'],view=view,branches=[])
        max_workers = int(self.measure_options.get('max_vlm_workers', 1))

        def _do_chart_type(ct):
            chart_image = view['image_path']
            up_rc = None
            if bool(self.measure_options.get('upscale_small_vlm_read', False)):
                from .axis_view import prepare_vlm_read_image
                chart_image, up_rc = prepare_vlm_read_image(chart_image, folder / 'vlm_chart_type_upscaled.png')
            try:
                with timed(ct,'vlm_chart_type',view_id=view['view_id']):
                    chart = self.vlm.infer_task('chart_type',chart_image,images_id=source.name,image_son_id=view['image_son_id'])
                return chart, None, up_rc
            except Exception as exc:
                return dict(chart_type=dict(types=[],other_types=[],complete=False,issues=[])), f'{type(exc).__name__}: {exc}', up_rc

        if max_workers > 1:
            t_mask, t_ct = [], []
            with ThreadPoolExecutor(max_workers=2) as pool:
                f_mask = pool.submit(self._predict_masks, view, folder/'mask', t_mask)
                f_ct = pool.submit(_do_chart_type, t_ct)
                scoped = f_mask.result()
                chart, ct_err, up_rc = f_ct.result()
            t.extend(t_mask)
            t.extend(t_ct)
        else:
            scoped = self._predict_masks(view, folder/'mask', t)
            chart, ct_err, up_rc = _do_chart_type(t)

        entry['mask_index']=str(folder/'mask/mask_index.json')
        if up_rc and up_rc.get('applied'):
            entry['vlm_read_upscale'] = up_rc
        if ct_err is not None:
            entry['chart_type_error'] = ct_err
        entry['chart_type'] = chart
        save_json(folder/'chart_type.json',chart)
        kinds = []
        for raw in chart['chart_type']['other_types']:
            kind = raw.strip().lower()
            if kind and kind not in kinds:kinds.append(kind)
        # F2D measures curve/scatter/bar from ISeg Masks only. Every other
        # observed family keeps an explicit held branch with its observed name;
        # there is no RGB measurement fallback to erase or bypass that fact.
        for kind in kinds:
            entry['branches'].append(dict(branch=kind,status='held',reason='unsupported_chart_family'))
        if chart['chart_type']['types'] or scoped['parents'] or not chart['chart_type']['complete']:
            try:
                mask_folder = folder/'mask'
                branch = self._mask_branch(view,source,mask_folder,chart,scoped,timings=t)
                entry['branches'].append(branch)
                entry.update(semantic=branch['semantic'],input_contract=branch['input_contract'],mask_index=branch['mask_index'])
            except Exception as exc:
                branch=dict(branch='mask',status='failed',error=f'{type(exc).__name__}: {exc}')
                if (mask_folder/'mask_index.json').is_file():
                    branch['mask_index']=str(mask_folder/'mask_index.json');entry['mask_index']=branch['mask_index']
                entry['branches'].append(branch)
        elif not kinds or not chart['chart_type']['complete']:
            entry['branches'].append(dict(branch='mask',status='held',reason='vlm_mask_family_unresolved',mask_index=entry['mask_index']))
        components = [dict(c,branch=b['branch']) for b in entry['branches'] for c in b.get('measurement',{}).get('components',[])]
        candidates = sum(b.get('measurement',{}).get('candidate_count',0) for b in entry['branches'])
        released = sum(b.get('measurement',{}).get('released_count',0) for b in entry['branches'])
        complete = bool(entry['branches']) and chart['chart_type']['complete'] and all(b['status']=='complete' for b in entry['branches'])
        status = 'complete' if complete else 'partial' if released else 'failed' if entry['branches'] and all(b['status']=='failed' for b in entry['branches']) else 'held'
        rels = [b['measurement']['reliability_summary'] for b in entry['branches'] if isinstance(b.get('measurement',{}).get('reliability_summary'), dict)]
        entry.update(status=status,measurement=dict(status=status,components=components,candidate_count=candidates,released_count=released))
        if rels:
            mean_u = sum(r['uncertainty'] for r in rels) / len(rels)
            entry['reliability_summary'] = dict(formula=rels[0]['formula'], uncertainty=round(mean_u, 6), confidence=round(1.0 - mean_u, 6))
        entry['model_quality'] = [dict(branch=b['branch'],**b['measurement']['model_provenance']) for b in entry['branches']
                                 if 'model_provenance' in b.get('measurement',{})]
        return entry

    def run(self, source, output, *, soft_mask=None):
        from .input_view import normalize_source,whole_image_view,panel_model_view
        output,source = Path(output).resolve(),Path(source).resolve()
        if output.exists() and any(output.iterdir()):
            raise FileExistsError('Extraction needs a new or empty run directory')
        output.mkdir(parents=True,exist_ok=True)
        result = dict(format='f2d-result.v1',source=str(source),source_sha256=sha256(source),
                      status='failed',views=[],candidate_count=0,released_count=0,
                      routing=dict(decision='not_reached',detector_status='skipped',crop_applied=False,scope='single_inset_subplot'))
        self.timings=[]
        result['stage_timings']=self.timings
        client_traces = getattr(self.vlm.client, 'response_traces', None)
        client_lock = getattr(self.vlm.client, '_trace_lock', None)
        if isinstance(client_traces, list) and len(client_traces) > 2048:
            if client_lock is not None:
                with client_lock:
                    if len(client_traces) > 2048:
                        del client_traces[:-256]
            else:
                del client_traces[:-256]
        trace_start = len(client_traces) if isinstance(client_traces, list) else 0
        try:
            with timed(self.timings,'input_normalization'):
                normalization=normalize_source(source,output/'input',soft_mask)
            with timed(self.timings,'vlm_layout'):
                try:
                    layout=self.vlm.infer_task('layout',normalization['image_path'],images_id=source.name,image_son_id=None)
                except Exception as exc:
                    result['layout_error']=f'{type(exc).__name__}: {exc}'
                    layout=dict(layout=dict(layout_type='unknown',complete=False,issues=[]))
            save_json(output/'layout_observation.json',layout)
            observed=layout['layout'];kind=observed['layout_type']
            result['layout_observation']=layout
            split=kind in ('inset','subplot')
            routing=dict(layout_type=kind,layout_complete=observed['complete'],
                decision='yolo_panel_split' if split else 'single_full_image' if kind=='single' else 'unclassified_full_image',
                detector_status='requested' if split else 'skipped',
                crop_applied=False,scope='single_inset_subplot',source='vlm_layout_observation')
            result['routing']=routing
            crops=None
            if split:
                from scr.cv_crop import crop_panels
                try:
                    with timed(self.timings,'crop_detect_normalize'):
                        if self.detector is None:self.detector=self.detector_factory()
                        crops=crop_panels(source,output/'panels',self.detector,soft_mask=soft_mask,
                            layout=kind,**self.crop_options)
                        routing['detector_status']=crops['status']
                        if crops['views']:
                            crops['views']=[panel_model_view(v,output/'panels'/'model') for v in crops['views']]
                            routing['crop_applied']=True
                            routing['panel_count']=len(crops['views'])
                            routing['split_resolved']=len(crops['views'])>1
                        else:
                            routing['errors']=crops['errors']
                            crops=None
                except Exception as exc:
                    routing.update(detector_status='failed',errors=[dict(message=f'{type(exc).__name__}: {exc}')])
                    crops=None
            if crops is None:
                with timed(self.timings,'single_full_image_view'):
                    crops=whole_image_view(normalization,output/'input')
                if split or kind!='single':
                    routing['decision']='unsplit_full_image_recovery'
                    crops['views'][0]['view_origin']='full_image_recovery'
                    crops['detector']=dict(status=routing['detector_status'])
                    crops['hierarchy']['method']='unsplit_source_recovery'
            reconciliation=dict(format='f2d-physical-layout.v3',status='confirmed',
                method=(crops.get('hierarchy') or {}).get('method'),
                panels=(crops.get('hierarchy') or {}).get('panels',[]))
            result['physical_layout']=reconciliation
            save_json(output/'crop_manifest.json',crops)
            def _run_one_view(view):
                folder = output/'views'/view['view_id']
                folder.mkdir(parents=True,exist_ok=False)
                entry = dict(view_id=view['view_id'],status='failed',view=view)
                vt = []
                prev_t = getattr(self._local, 'timings', None)
                self._local.timings = vt
                try:
                    if view['status']=='empty_scope':
                        entry.update(status='held',stage='physical_scope',reason='empty_scope')
                    else:
                        entry = self._view(view,source,folder)
                except Exception as exc:
                    entry.update(stage='view',error=f'{type(exc).__name__}: {exc}')
                finally:
                    self._local.timings = prev_t
                save_json(folder/'result.json',entry)
                return entry, vt

            max_view_workers = max(1, min(int(self.measure_options.get('max_vlm_workers', 1)), len(crops['views'])))
            if max_view_workers > 1 and len(crops['views']) > 1:
                with ThreadPoolExecutor(max_workers=max_view_workers) as pool:
                    view_outcomes = list(pool.map(_run_one_view, crops['views']))
            else:
                view_outcomes = [_run_one_view(v) for v in crops['views']]
            for entry, vt in view_outcomes:
                result['views'].append(entry)
                self.timings.extend(vt)
            result['candidate_count'] = sum(v.get('measurement',{}).get('candidate_count',0) for v in result['views'])
            result['released_count'] = sum(v.get('measurement',{}).get('released_count',0) for v in result['views'])
            result['model_quality'] = [dict(view_id=v['view_id'],**q) for v in result['views'] for q in v.get('model_quality',[])]
            result['status'] = ('complete' if crops['status']=='complete' and result['views'] and all(v['status']=='complete' for v in result['views'])
                else 'partial' if result['released_count'] else 'failed' if result['views'] and all(v['status']=='failed' for v in result['views']) else 'held')
            view_rels = [v['reliability_summary'] for v in result['views'] if isinstance(v.get('reliability_summary'), dict)]
            if view_rels:
                mean_u = sum(r['uncertainty'] for r in view_rels) / len(view_rels)
                result['reliability_summary'] = dict(formula=view_rels[0]['formula'], uncertainty=round(mean_u, 6), confidence=round(1.0 - mean_u, 6))
            if crops['status']=='failed':result.update(status='failed',crop_errors=crops.get('errors',[]))
            if not result['views']:result['reason']='no_confirmed_panel_detections'
        except Exception as exc:
            result.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        finally:
            save_json(output/'stage_timings.json',self.timings)
            save_json(output/'provider_traces.json',getattr(self.vlm.client,'response_traces',[])[trace_start:])
            result['source_unchanged'] = sha256(source)==result['source_sha256']
            if not result['source_unchanged']:result.update(status='failed',error='source_changed_during_run')
            save_json(output/'result.json',result)
        return result
