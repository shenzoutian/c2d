from PIL import Image,ImageDraw

from scr.cv_crop.layout import multi_panel_candidates


def test_bars_inside_main_do_not_become_inset_crops():
    image=Image.new('RGB',(400,300),'white')
    draw=ImageDraw.Draw(image)
    draw.rectangle((22,12,384,277),outline='black')
    draw.rectangle((215,165,360,236),outline='black')
    for x,top in [(50,35),(92,68),(134,45)]:
        draw.rectangle((x,top,x+35,147),fill='#204077',outline='black')
    boxes,_,_=multi_panel_candidates([],image,'inset')
    assert len(boxes)==2
    assert boxes[1].parent_index==0
    assert boxes[1].bbox[0]<215/400<boxes[1].bbox[2]
    assert boxes[1].bbox[1]<165/300<boxes[1].bbox[3]


def test_same_size_white_sibling_insets_are_preserved():
    image=Image.new('RGB',(400,300),'white')
    draw=ImageDraw.Draw(image)
    for coords in [(12,12,384,277),(38,45,143,120),(182,45,287,120)]:
        draw.rectangle(coords,outline='black')
    boxes,_,_=multi_panel_candidates([],image,'inset')
    assert len(boxes)==3
