"""The nest map labeler reads and writes LabelMe nest maps as LabelNests and the 2021 analysis expect."""
import csv
import gzip
import json
import os
import stat
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PyQt6.QtCore import QPoint, QPointF, QSettings, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialog, QMessageBox

import gui.nest_map_labeler as labeler
from core.ejected_larvae import parse_seen, seen_details, seen_text
from core.ejected_larvae import table_path as ejected_table_path
from core.nest_maps import (EJECTED_LARVAE_BGR, EJECTED_LARVAE_LABELS, HISTORY_DIR, PROBE_TIP_BGR, PROBE_TIP_LABELS, Saver,
                            annotated_path, colony_of, csv_path, csv_text, file_status, is_ejected_larvae_label,
                            is_probe_tip_label, json_path, labels_for,
                            list_nest_images, neighbours, new_map_data, read_nest_map, render_annotated,
                            seeded_map_data, shape_type_for_label)

# One application for the whole module: Qt cannot destroy and recreate it between tests.
APP = QApplication.instance() or QApplication([])
WIDTH, HEIGHT = 400, 300
DAY_ONE_SHAPES = [
    {'label': 'Pupae (circles)', 'points': [[100.0, 100.0], [120.0, 100.0]], 'group_id': 1, 'description': '',
     'shape_type': 'circle', 'flags': {}, 'mask': None},
    {'label': 'Eggs perimeter (polygons)', 'points': [[200.0, 50.0], [260.0, 50.0], [260.0, 110.0], [200.0, 110.0]],
     'group_id': None, 'description': '', 'shape_type': 'polygon', 'flags': {}, 'mask': None},
    {'label': 'Eggs (points)', 'points': [[230.0, 80.0]], 'group_id': None, 'description': '',
     'shape_type': 'point', 'flags': {}, 'mask': None},
    {'label': 'Nest perimeter (polygon)', 'points': [[20.0, 20.0], [380.0, 20.0], [380.0, 280.0], [20.0, 280.0]],
     'group_id': None, 'description': '', 'shape_type': 'polygon', 'flags': {}, 'mask': None},
]


def _image(path, value):
    image = np.full((HEIGHT, WIDTH, 3), value, np.uint8)
    cv2.circle(image, (100, 100), 20, (0, 0, 200), -1)
    cv2.imwrite(str(path), image)


@pytest.fixture
def nest_folder(tmp_path):
    """Composite Nest Images/Colony_01 with three days, labels on the first, and the clutter of the real folders."""
    root = tmp_path / 'Composite Nest Images'
    colony = root / 'Colony_01'
    colony.mkdir(parents=True)
    days = [colony / f'col_1-2021-06-0{day}-nest_image.png' for day in (7, 8, 9)]
    for value, day in zip((90, 100, 110), days):
        _image(day, value)
    data = {'version': '5.8.1', 'flags': {}, 'shapes': DAY_ONE_SHAPES, 'imagePath': days[0].name,
            'imageData': 'aW1hZ2U=', 'imageHeight': HEIGHT, 'imageWidth': WIDTH}
    json_path(days[0]).write_text(json.dumps(data, indent=2))
    os.chmod(json_path(days[0]), 0o755)
    cv2.imwrite(str(annotated_path(days[0])), np.zeros((HEIGHT, WIDTH, 3), np.uint8))
    (colony / f'._{days[1].name}').write_bytes(b'\0\5\26\7AppleDouble')
    (colony / f'._{json_path(days[0]).name}').write_bytes(b'\0\5\26\7AppleDouble')
    (root / 'labelmerc').write_text("labels: ['Nest perimeter (polygon)', 'Eggs perimeter (polygons)', "
                                    "'Eggs (points)', 'Larvae (circles)', 'Pupae (circles)']\nshape_color: 'auto'  # x\n")
    return root, days


def test_listing_skips_apple_double_and_annotated_files_and_reads_the_colony_labelmerc(nest_folder):
    root, days = nest_folder
    assert list_nest_images(root) == days
    assert list_nest_images(days[0].parent) == days
    assert neighbours(days, days[0]) == (None, days[1])
    assert neighbours(days, days[2]) == (days[1], None)
    labels = labels_for(days[0].parent)
    assert labels.labels[:2] == ['Nest perimeter (polygon)', 'Eggs perimeter (polygons)']
    assert labels.source == root / 'labelmerc'
    assert [shape_type_for_label(label) for label in labels.labels] == ['polygon', 'polygon', 'point', 'circle', 'circle']


def test_csv_rows_match_the_legacy_converter():
    data = {'shapes': DAY_ONE_SHAPES + [{'label': 'odd', 'points': [[1, 2], [3, 4]], 'shape_type': 'linestrip'}]}
    assert csv_text(data).splitlines() == [
        'object index,label,label ID,vertex ID,shape,x,y,radius',
        '0,Pupae (circles),1,1,circle,100.0,100.0,20.0',
        '1,Eggs perimeter (polygons),,1,polygon,200.0,50.0,nan',
        '1,Eggs perimeter (polygons),,2,polygon,260.0,50.0,nan',
        '1,Eggs perimeter (polygons),,3,polygon,260.0,110.0,nan',
        '1,Eggs perimeter (polygons),,4,polygon,200.0,110.0,nan',
        '2,Eggs (points),,1,point,230.0,80.0,nan',
        '3,Nest perimeter (polygon),,1,polygon,20.0,20.0,nan',
        '3,Nest perimeter (polygon),,2,polygon,380.0,20.0,nan',
        '3,Nest perimeter (polygon),,3,polygon,380.0,280.0,nan',
        '3,Nest perimeter (polygon),,4,polygon,20.0,280.0,nan',
    ]
    assert csv_text(data).endswith('\r\n')  # csv.writer's line ends, as LabelNests wrote them
    # A real 2021 circle whose radius math.hypot gives one digit differently from the legacy formula.
    real = {'shapes': [{'label': 'Pupae (circles)', 'group_id': None, 'shape_type': 'circle',
                        'points': [[1444.666666666667, 1589.047619047619], [1499.4285714285716, 1641.4285714285713]]}]}
    assert csv_text(real).splitlines()[1].endswith(',75.78014506114053')


def _ejected(label, x, y):
    return {'label': label, 'points': [[x, y]], 'group_id': None, 'description': '', 'shape_type': 'point',
            'flags': {}, 'mask': None}


def test_ejected_larvae_are_points_kept_out_of_the_csv_with_colours_of_their_own():
    assert [shape_type_for_label(label) for label in EJECTED_LARVAE_LABELS] == ['point'] * 3
    assert all(is_ejected_larvae_label(label) for label in EJECTED_LARVAE_LABELS)
    assert not any(is_ejected_larvae_label(label) for label in ('Larvae (circles)', 'Queen larva (circles)', None))
    # Not brood in the nest, so not in the brood map, where the analysis would read them as larvae.
    first, second, third = EJECTED_LARVAE_LABELS
    data = {'shapes': [_ejected(first, 5.0, 6.0)] + DAY_ONE_SHAPES[:1] + [_ejected(second, 7.0, 8.0),
                                                                         _ejected(third, 9.0, 9.0)]}
    assert csv_text(data).splitlines() == ['object index,label,label ID,vertex ID,shape,x,y,radius',
                                           '1,Pupae (circles),1,1,circle,100.0,100.0,20.0']
    # The annotated image draws each time in its own colour, none of them a brood colour or the unknown one.
    colours = list(EJECTED_LARVAE_BGR.values())
    assert len(set(colours)) == 3 and (255, 0, 255) not in colours
    image = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    drawn = render_annotated(image, [_ejected(label, 60.0 + 80 * k, 60.0) for k, label in enumerate(EJECTED_LARVAE_LABELS)])
    assert [tuple(int(v) for v in drawn[60, 60 + 80 * k]) for k in range(3)] == colours


def test_where_a_point_was_seen_is_written_and_read_back():
    seen = seen_details('recording', '14:00:01', 'cooling', 'upper_cooling', 27.73, frame=1, frames=75)
    assert seen == {'view': 'recording', 'time': '14:00:01', 'frame': 1, 'frames': 75, 'phase': 'upper_cooling',
                    'analysis_phase': 'cooling', 'ambient_c': 27.73}
    assert seen_text(seen) == 'seen in recording 14:00:01 frame 1/75 (upper cooling, 27.7 \N{DEGREE SIGN}C)'
    # Points saved before the fields were added have only the sentence (the temperature to 0.1 °C).
    assert parse_seen(seen_text(seen)) == dict(seen, ambient_c=27.7)
    outside_bands = 'seen in timelapse 13:56:01 (cooling, 28.5 \N{DEGREE SIGN}C)'  # above the upper cooling band
    assert parse_seen(outside_bands) == {'view': 'timelapse', 'time': '13:56:01', 'phase': None,
                                         'analysis_phase': 'cooling', 'ambient_c': 28.5}
    assert seen_text(parse_seen(outside_bands)) == outside_bands
    off_ramp = seen_details('timelapse', '09:00:01')
    assert seen_text(off_ramp) == 'seen in timelapse 09:00:01' and parse_seen('seen in timelapse 09:00:01') == off_ramp
    assert parse_seen('') is None and parse_seen('a note') is None


def test_ejected_larvae_are_listed_in_one_table_kept_up_to_date(nest_folder):
    root, days = nest_folder
    first, second, _ = EJECTED_LARVAE_LABELS
    table = root / 'ejected_larvae.csv'
    saver = Saver()
    # A map without ejected larvae starts no table.
    assert table not in saver.save(days[0], read_nest_map(days[0])) and not table.exists()

    # Another colony's map saved before there was a table, with one point described in the old way only.
    other = root / 'Colony_02' / 'col_2-2021-06-08-nest_image.png'
    other.parent.mkdir()
    _image(other, 80)
    old = dict(_ejected(second, 30.0, 40.0), description='seen in timelapse 13:56:01 (cooling, 28.5 \N{DEGREE SIGN}C)')
    json_path(other).write_text(json.dumps({'shapes': [old], 'imagePath': other.name}))

    recorded = dict(_ejected(first, 5.5, 6.25), description='seen in recording 11:00:01 frame 2/5 (lower cooling, '
                                                          '10.0 \N{DEGREE SIGN}C)  edited',
                    seen=seen_details('recording', '11:00:01', 'cooling', 'lower_cooling', 10.04, 2, 5))
    data = new_map_data(days[1], (WIDTH, HEIGHT), DAY_ONE_SHAPES[:1] + [_ejected(second, 7.0, 8.0), recorded])
    assert table in saver.save(days[1], data)
    header, *rows = table.read_text().splitlines()
    assert header == ('colony,day,time_point,label,x,y,seen_in,recording_time,frame,phase,analysis_phase,ambient_c,'
                      'description,map,object_index')
    assert rows == [  # every map in the folder, by map, then time point and drawing order
        # The fields, not the description, which was edited.
        f'1,2021-06-08,1,"{first}",5.5,6.25,recording,11:00:01,2,lower_cooling,cooling,10.04,'
        f'"seen in recording 11:00:01 frame 2/5 (lower cooling, 10.0 °C)  edited",'
        f'Colony_01/col_1-2021-06-08-nest_image.json,2',
        f'1,2021-06-08,2,"{second}",7.0,8.0,,,,,,,,Colony_01/col_1-2021-06-08-nest_image.json,1',
        f'2,2021-06-08,2,"{second}",30.0,40.0,timelapse,13:56:01,,,cooling,28.5,'
        f'"seen in timelapse 13:56:01 (cooling, 28.5 °C)",Colony_02/col_2-2021-06-08-nest_image.json,0']
    assert not any(row.startswith('1,2021-06-07') for row in rows)

    # Saving again unchanged leaves the table alone; a moved point is updated in place.
    assert table not in saver.save(days[1], data)
    before = table.read_bytes()
    saver = Saver()  # a later labeling session keeps the table as it was before it, once
    for x in (9.0, 9.25):
        data['shapes'][1]['points'] = [[x, 9.5]]
        saver.save(days[1], data)
    assert ',9.25,9.5,' in table.read_text() and table.read_text().count('Colony_01/') == 2
    history = [p for p in (root / HISTORY_DIR).iterdir() if p.name.startswith('ejected_larvae.csv.')]
    assert len(history) == 1 and history[0].read_bytes() == before

    # Removing a map's labels takes its points out; a rebuild reads every map afresh.
    saver.remove_labels(days[1])
    assert table.read_text().count('\n') == 2 and 'Colony_02/' in table.read_text()
    table.write_text('not a table')
    assert saver.rebuild_ejected_larvae([days[0], other]) == [(table, 1)]
    assert table.read_text().splitlines()[1].startswith('2,2021-06-08,2,')

    # Outside colony folders the table sits beside the images.
    assert ejected_table_path(root.parent / 'start_of_ramp_images' / 'col_12-2021-06-12_13-00-01.png') == (
        root.parent / 'start_of_ramp_images' / 'ejected_larvae.csv')


def test_only_days_of_one_colony_are_neighbours(tmp_path):
    ramp = tmp_path / 'start_of_ramp_images'
    ramp.mkdir()
    shots = [ramp / f'col_{n}-2021-06-12_13-00-01.png' for n in (10, 11)]
    for shot in shots:
        _image(shot, 50)
    assert neighbours(shots, shots[1]) == (None, None)
    assert colony_of('col_12-2021-06-12-nest_image.png') == 12 and colony_of('nest.png') is None


def test_saving_an_unchanged_map_rewrites_it_byte_for_byte_and_keeps_the_old_files_once(nest_folder):
    _, days = nest_folder
    original = json_path(days[0]).read_bytes()
    saver = Saver()
    written = saver.save(days[0], read_nest_map(days[0]))
    assert written == [json_path(days[0]), csv_path(days[0]), annotated_path(days[0])]
    assert json_path(days[0]).read_bytes() == original
    assert stat.S_IMODE(json_path(days[0]).stat().st_mode) == 0o755
    history = sorted(p.name for p in (days[0].parent / HISTORY_DIR).iterdir())
    assert len(history) == 1 and history[0].startswith(json_path(days[0]).name + '.') and history[0].endswith('.bak')
    assert csv_path(days[0]).read_text().startswith('object index,label')
    assert cv2.imread(str(annotated_path(days[0]))).any()
    assert not file_status(days[0]).csv_stale and not file_status(days[0]).annotated_stale

    data = read_nest_map(days[0])
    data['shapes'][0]['points'][1] = [130.0, 100.0]
    saver.save(days[0], data)
    history = sorted((days[0].parent / HISTORY_DIR).iterdir())
    # Only the files as they were before this session: the JSON (there was no CSV), not one copy per save.
    # The annotated image is drawn from the labels, so it is not kept.
    assert len(history) == 1
    assert json.loads(history[0].read_text())['shapes'][0]['points'][1] == [120.0, 100.0]
    assert read_nest_map(days[0])['shapes'][0]['points'][1] == [130.0, 100.0]
    assert read_nest_map(days[0])['imageData'] == 'aW1hZ2U='
    assert not any(p.name.startswith('.') and p.suffix == '.tmp' for p in days[0].parent.iterdir())


def test_seeding_copies_the_shapes_with_the_new_image_embedded(nest_folder):
    _, days = nest_folder
    previous = read_nest_map(days[0])
    previous['shapes'].append(_ejected(EJECTED_LARVAE_LABELS[0], 5.0, 6.0))  # seen in that day's recordings only
    data = seeded_map_data(previous, days[1], (WIDTH, HEIGHT))
    assert data['shapes'] == DAY_ONE_SHAPES and data['imagePath'] == days[1].name
    assert data['imageData'] != 'aW1hZ2U=' and data['imageHeight'] == HEIGHT


def test_removing_labels_keeps_them_in_the_history(nest_folder):
    _, days = nest_folder
    moved = Saver().remove_labels(days[0])
    assert not json_path(days[0]).exists() and json.loads(moved.read_text())['shapes'] == DAY_ONE_SHAPES


def test_annotated_image_draws_every_shape_and_a_legend():
    image = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    drawn = render_annotated(image, DAY_ONE_SHAPES)
    assert tuple(drawn[100, 120]) == (128, 128, 0)  # the pupa circle's outline, LabelNests' colour
    assert drawn[HEIGHT - 40, 40].any()  # legend swatch
    assert not image.any()


# --------------------------------------------------------------------------------------------- window

def found(monkeypatch, images=None, videos=None, frames=None, ramp=None):
    """What the window finds by itself: these folders instead of anything on this computer."""
    monkeypatch.setattr(labeler, 'find_nest_images_folder', lambda: images)
    monkeypatch.setattr(labeler, 'find_recordings_folder', lambda: videos)
    monkeypatch.setattr(labeler, 'find_frames_folder', lambda: frames)
    monkeypatch.setattr(labeler, 'find_ramp_data', lambda start: ramp)


@pytest.fixture
def window(nest_folder, tmp_path, monkeypatch):
    app = APP
    settings = tmp_path / 'settings.ini'
    monkeypatch.setattr(labeler, 'QSettings', lambda: QSettings(str(settings), QSettings.Format.IniFormat))
    found(monkeypatch)  # never this computer's drives or analysis tables
    root, days = nest_folder
    win = labeler.NestMapLabeler(root)
    win.resize(1200, 800)
    win.show()
    QTest.qWaitForWindowExposed(win)
    win.fit_all()
    app.processEvents()
    yield win, days
    win.saved_signature = labeler.shapes_signature(win.shapes)  # nothing to ask about on close
    win.close()


def _view_point(canvas, x, y):
    return canvas.mapFromScene(QPointF(x, y))


def press(canvas, x, y, modifier=Qt.KeyboardModifier.NoModifier):
    QTest.mousePress(canvas.viewport(), Qt.MouseButton.LeftButton, modifier, _view_point(canvas, x, y))


def move(canvas, x, y):
    QTest.mouseMove(canvas.viewport(), _view_point(canvas, x, y))


def release(canvas, x, y):
    QTest.mouseRelease(canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                       _view_point(canvas, x, y))


def click(canvas, x, y, modifier=Qt.KeyboardModifier.NoModifier):
    press(canvas, x, y, modifier)
    release(canvas, x, y)


def accept_label(monkeypatch, label, group=''):
    def exec_(dialog):
        dialog.label_edit.setText(label)
        dialog.group_edit.setText(group)
        return QDialog.DialogCode.Accepted
    monkeypatch.setattr(labeler.LabelDialog, 'exec', exec_)


def answer(monkeypatch, button):
    asked = []
    monkeypatch.setattr(QMessageBox, 'question', lambda *args, **kwargs: asked.append(args[2]) or button)
    return asked


def test_the_window_opens_the_colony_folder_with_its_labels(window):
    win, days = window
    assert win.image == days[0]
    assert [win.image_list.item(i).text()[2:] for i in range(3)] == [f'Colony_01/{d.name}' for d in days]
    assert win.shape_list.count() == 4
    labels = {win.label_list.item(i).data(Qt.ItemDataRole.UserRole): win.label_list.item(i).text()
              for i in range(win.label_list.count())}
    assert labels['Pupae (circles)'] == 'Pupae (circles)  (1)'
    assert 'Labels saved' in win.banner.text() and not win.is_dirty()


def test_drawing_a_circle_asks_for_a_label_and_group(window, monkeypatch):
    win, _ = window
    accept_label(monkeypatch, 'Larvae (circles)', '7')
    win.set_mode('circle')
    click(win.canvas, 300, 200)
    move(win.canvas, 315, 200)
    click(win.canvas, 315, 200)
    shape = win.shapes[-1]
    assert shape['label'] == 'Larvae (circles)' and shape['group_id'] == 7 and shape['shape_type'] == 'circle'
    (cx, cy), (ex, ey) = shape['points']
    assert abs(cx - 300) < 2 and abs(cy - 200) < 2 and abs(ex - 315) < 2
    assert list(shape) == ['label', 'points', 'group_id', 'description', 'shape_type', 'flags', 'mask']
    assert win.is_dirty() and win.canvas.selected == [4]
    win.undo()
    assert len(win.shapes) == 4 and not win.is_dirty()
    win.redo()
    assert len(win.shapes) == 5


def test_a_double_click_in_point_mode_makes_one_point(window, monkeypatch):
    win, _ = window
    accept_label(monkeypatch, 'Eggs (points)')
    win.set_mode('point')
    click(win.canvas, 300, 150)
    QTest.mouseDClick(win.canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                      _view_point(win.canvas, 300, 150))
    assert [s['shape_type'] for s in win.shapes[4:]] == ['point']


def test_ejected_larvae_are_marked_as_points_saved_in_the_json_and_counted(window, monkeypatch):
    win, days = window
    label = EJECTED_LARVAE_LABELS[1]
    accept_label(monkeypatch, label)
    win.set_mode('point')
    for x in (300, 340):
        click(win.canvas, x, 150)
    assert [s['label'] for s in win.shapes[4:]] == [label, label]
    blue, green, red = EJECTED_LARVAE_BGR[label]
    assert win.color_for(label).getRgb()[:3] == (red, green, blue)
    counts = {win.label_list.item(i).data(Qt.ItemDataRole.UserRole): win.label_list.item(i).text()
              for i in range(win.label_list.count())}
    assert counts[label] == f'{label}  (2)'
    assert win.save()
    assert [s['label'] for s in read_nest_map(days[0])['shapes']].count(label) == 2
    assert 'Ejected' not in csv_path(days[0]).read_text()


def test_probe_tips_are_points_in_their_rectangles_colours_and_never_read_as_a_probe():
    assert [shape_type_for_label(label) for label in PROBE_TIP_LABELS] == ['point', 'point']
    assert all(is_probe_tip_label(label) for label in PROBE_TIP_LABELS)
    assert not any(is_probe_tip_label(label) for label in ('left temp probe (rectangle)', 'Eggs (points)', None))
    # The 2021 analysis scripts find the probe rectangles by "temp probe" and read "larva" as larvae.
    assert not any('temp probe' in label.lower() or 'larva' in label.lower() for label in PROBE_TIP_LABELS)
    # In the annotated image each tip takes its rectangle's colour: red left, orange right.
    assert PROBE_TIP_BGR == {'left probe tip (point)': (0, 0, 255), 'right probe tip (point)': (0, 165, 255)}
    image = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    drawn = render_annotated(image, [_ejected(label, 60.0 + 80 * k, 60.0) for k, label in enumerate(PROBE_TIP_LABELS)])
    assert [tuple(int(v) for v in drawn[60, 60 + 80 * k]) for k in range(2)] == list(PROBE_TIP_BGR.values())
    # Kept in the brood-map CSV as points, and carried onto the next day like the rectangles.
    data = {'shapes': DAY_ONE_SHAPES[:1] + [_ejected(PROBE_TIP_LABELS[0], 5.0, 6.0)]}
    assert csv_text(data).splitlines()[2].split(',')[:7] == ['1', 'left probe tip (point)', '', '1', 'point', '5.0', '6.0']


def test_a_probe_tip_is_marked_as_a_point_in_its_rectangles_colour_and_saved(window, monkeypatch):
    win, days = window
    tip = PROBE_TIP_LABELS[0]
    accept_label(monkeypatch, tip)
    win.set_mode('point')
    click(win.canvas, 300, 150)
    assert [(s['label'], s['shape_type']) for s in win.shapes[4:]] == [(tip, 'point')]
    assert win.color_for(tip) == win.color_for('left temp probe (rectangle)')
    assert win.save()
    assert [s['label'] for s in read_nest_map(days[0])['shapes']].count(tip) == 1
    assert tip in csv_path(days[0]).read_text()


def test_a_circle_moves_on_the_first_drag_and_resizes_from_its_outline(window):
    win, _ = window
    canvas = win.canvas
    press(canvas, 100, 100)
    move(canvas, 110, 105)
    release(canvas, 110, 105)
    (cx, cy), _ = win.shapes[0]['points']
    assert abs(cx - 110) < 2 and abs(cy - 105) < 2
    press(canvas, 110, 85)  # on the outline, radius 20 above the centre
    move(canvas, 110, 75)
    release(canvas, 110, 75)
    from core.nest_maps import circle_radius
    assert abs(circle_radius(win.shapes[0]['points']) - 30) < 2
    win.undo()
    win.undo()
    assert win.shapes[0]['points'] == DAY_ONE_SHAPES[0]['points']


def test_dragging_inside_an_unselected_polygon_pans_and_a_click_selects_it(window):
    win, _ = window
    canvas = win.canvas
    canvas.zoom_by(3)
    x, y = 300.0, 200.0  # inside the nest perimeter only
    canvas.centerOn(QPointF(x, y))
    QApplication.processEvents()
    scroll = canvas.horizontalScrollBar().value(), canvas.verticalScrollBar().value()
    start = _view_point(canvas, x, y)
    QTest.mousePress(canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, start)
    QTest.mouseMove(canvas.viewport(), start + QPoint(-40, -40))
    QTest.mouseRelease(canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                       start + QPoint(-40, -40))
    assert (canvas.horizontalScrollBar().value(), canvas.verticalScrollBar().value()) == (scroll[0] + 40, scroll[1] + 40)
    assert win.shapes[3]['points'] == DAY_ONE_SHAPES[3]['points'] and not win.undo_stack and canvas.selected == []
    click(canvas, *_scene(canvas, canvas.viewport().rect().center()))
    assert canvas.selected == [3]


def _scene(canvas, view_point):
    point = canvas.mapToScene(view_point)
    return point.x(), point.y()


def test_the_smallest_shape_under_the_cursor_is_picked(window):
    win, _ = window
    click(win.canvas, 210, 100)  # inside both the egg patch and the nest perimeter
    assert win.canvas.selected == [1]


def test_polygon_drawing_closes_on_the_first_point_and_vertices_can_be_added_and_removed(window, monkeypatch):
    win, _ = window
    accept_label(monkeypatch, 'Eggs perimeter (polygons)')
    win.set_mode('polygon')
    for x, y in ((60, 200), (120, 200), (120, 250), (60, 250), (60, 200)):
        click(win.canvas, x, y)
    egg = win.shapes[-1]
    assert egg['shape_type'] == 'polygon' and len(egg['points']) == 4
    win.set_mode('edit')
    QTest.mouseDClick(win.canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                      _view_point(win.canvas, 90, 200))
    assert len(egg['points']) == 5
    move(win.canvas, 90, 200)
    win.remove_point()
    assert len(egg['points']) == 4


def test_label_edit_copy_paste_and_hiding(window, monkeypatch):
    win, _ = window
    win.canvas.select([0])
    accept_label(monkeypatch, 'Larvae (circles)', '')
    win.edit_label()
    assert win.shapes[0]['label'] == 'Larvae (circles)' and win.shapes[0]['group_id'] is None
    win.copy_shapes()
    win.paste_shapes()
    assert len(win.shapes) == 5 and win.shapes[4]['points'] == win.shapes[0]['points']
    win.delete_shapes()
    assert len(win.shapes) == 4
    item = next(win.label_list.item(i) for i in range(win.label_list.count())
                if win.label_list.item(i).data(Qt.ItemDataRole.UserRole) == 'Eggs (points)')
    item.setCheckState(Qt.CheckState.Unchecked)
    assert not win._shape_visible(2, win.shapes[2]) and win._shape_visible(0, win.shapes[0])


def test_an_unlabelled_day_starts_from_the_day_before_and_saving_writes_every_file(window, monkeypatch):
    win, days = window
    win.next_image()
    assert win.image == days[1] and win.seeded_from == days[0]
    assert len(win.shapes) == 4 and win.is_dirty() and 'copy of col_1-2021-06-07' in win.banner.text()
    asked = answer(monkeypatch, QMessageBox.StandardButton.Cancel)
    win.next_image()
    assert asked and win.image == days[1]
    assert win.save()
    saved = read_nest_map(days[1])
    assert saved['imagePath'] == days[1].name and len(saved['shapes']) == 4
    assert csv_path(days[1]).exists() and annotated_path(days[1]).exists()
    assert win.image_list.item(1).text().startswith('✓')
    win.next_image()
    assert win.seeded_from == days[1]
    answer(monkeypatch, QMessageBox.StandardButton.Discard)
    win.previous_image()
    assert win.image == days[1] and not json_path(days[2]).exists()


def test_ctrl_wheel_zooms_around_the_cursor(window):
    from PyQt6.QtGui import QWheelEvent
    canvas = window[0].canvas
    canvas.zoom_by(2)
    QApplication.processEvents()
    at = _view_point(canvas, 150, 120)
    before_scale, under = canvas.scale_factor(), canvas.mapToScene(at)
    QApplication.sendEvent(canvas.viewport(), QWheelEvent(
        QPointF(at), QPointF(canvas.viewport().mapToGlobal(at)), QPoint(0, 0), QPoint(0, 120),
        Qt.MouseButton.NoButton, Qt.KeyboardModifier.ControlModifier, Qt.ScrollPhase.NoScrollPhase, False))
    after = canvas.mapToScene(at)
    assert canvas.scale_factor() == pytest.approx(before_scale * 1.25)
    assert abs(after.x() - under.x()) < 2 and abs(after.y() - under.y()) < 2


def test_day_panes_show_the_neighbouring_days_in_step(window):
    win, days = window
    win.set_beside('next')
    QApplication.processEvents()
    pane = win.next_pane
    assert pane.isVisible() and pane.image == days[1] and '(no labels)' in pane.title.text()
    win.canvas.zoom_by(2)
    QApplication.processEvents()
    assert abs(pane.canvas.scale_factor() - win.canvas.scale_factor()) < 1e-6


# --------------------------------------------------------------------------------------------- recordings

TIMES = ('09-00-01', '11-00-01', '12-00-01', '15-00-01')  # one recording in each ramp phase below


def _mjpeg(path, frames=5):
    """A raw MJPEG stream like the 2021 recordings: JPEGs one after another, frame n brightness 40n."""
    jpegs = []
    for n in range(frames):
        image = np.full((HEIGHT, WIDTH, 3), 40 * n, np.uint8)
        jpegs.append(cv2.imencode('.jpg', image)[1].tobytes())
    path.write_bytes(b''.join(jpegs))


def _ramp_tables(folder):
    """The analysis tables for colony 1, ramped on 2021-06-07, and colony 2 with a flagged ambient probe."""
    folder.mkdir(parents=True)
    (folder / 'ramp_metadata.csv').write_text(
        'colony_id,recording_date,ramp_start,ramp_coldest,ramp_hottest,ramp_stop,return_to_baseline_at,'
        'baseline_split_status\n'
        '1,2021-06-07,2021-06-07 08:00:00,2021-06-07 12:00:00,2021-06-07 17:00:00,2021-06-07 18:00:00,'
        '2021-06-07 15:30:00,observed_27c_return\n'
        '2,2021-06-07,2021-06-07 08:00:00,2021-06-07 12:00:00,2021-06-07 17:00:00,2021-06-07 18:00:00,'
        'NA,flagged_ambient_probe\n')
    rows = ['"probe","minute","n_readings","n_valid","n_conflicts","n_invalid","raw_c","clean_c","colony_id"']
    for minute, value in (('09:00', 25.0), ('11:00', 10.0), ('12:00', 12.0), ('15:00', 22.0)):
        rows.append(f'2,"2021-06-07 {minute}",1,1,0,0,{value},{value},1')
        rows.append(f'0,"2021-06-07 {minute}",1,1,0,0,30,30,1')  # a brood probe: ignored
    rows.append('2,"2021-06-08 09:00",1,1,0,0,20,20,1')  # not the ramp day: ignored
    rows.append('2,"2021-06-07 13:00",1,1,0,0,NA,NA,2')
    with gzip.open(folder / 'temperature_minutes.csv.gz', 'wt') as handle:
        handle.write('\n'.join(rows) + '\n')
    return folder


@pytest.fixture
def recordings(tmp_path):
    """Spring_2021_low_elevation/Colony_1 (tagged 06-07-21)/spring_2021_video/col_1-2021-06-07/ with 4 videos,
    each beside a dated per-recording folder; the composite's frames of that day on another drive; and the
    analysis's ramp tables."""
    root = tmp_path / 'drives'
    day = root / 'Spring_2021_low_elevation' / 'Colony_1 (tagged 06-07-21)' / 'spring_2021_video' / 'col_1-2021-06-07'
    day.mkdir(parents=True)
    for time in TIMES:
        _mjpeg(day / f'col_1-2021-06-07_{time}.mjpeg')
        (day / f'col_1-2021-06-07_{time}').mkdir()
        (day / f'col_1-2021-06-07_{time}_raw.csv').write_text('filename,frame\n')
    frames_root = root / '2021 Data Nest Images'
    stills = frames_root / 'Colony_1' / 'spring_2021_video' / 'col_1-2021-06-07'
    stills.mkdir(parents=True)
    for n, time in enumerate(TIMES):
        _image(stills / f'col_1-2021-06-07_{time}.png', 30 + 50 * n)
    _image(stills / 'col_1-2021-06-07-nest_image.png', 10)
    ramp = _ramp_tables(tmp_path / '2021 Data Analysis' / 'analysis' / 'outputs' / 'data')
    return SimpleNamespace(root=root, day=day, stills=stills, frames=frames_root, ramp=ramp)


def test_recordings_of_a_composite_day_are_found_and_read_frame_by_frame(recordings):
    from core.nest_videos import (DayFolders, Recording, composite_frame, day_frames, day_name, day_recordings,
                                  recording_time, spread)
    root, day, stills = recordings.root, recordings.day, recordings.stills
    assert day_name('col_1-2021-06-07-nest_image.png') == 'col_1-2021-06-07' and day_name('frame.png') is None
    assert DayFolders(root).find('col_1-2021-06-07') == day  # videos win over the folder of still frames
    assert DayFolders(root).find('col_1-2021-06-07', frames=True) == stills  # the composite's own frames
    assert DayFolders(stills.parent).find('col_1-2021-06-07') == stills
    assert DayFolders(root).find('col_1-2021-06-30') is None
    assert [recording_time(p) for p in day_frames(stills)] == ['09:00:01', '11:00:01', '12:00:01', '15:00:01']
    videos = day_recordings(day)
    assert [recording_time(p) for p in videos] == ['09:00:01', '11:00:01', '12:00:01', '15:00:01']
    assert composite_frame(75) == 36 and composite_frame(5) == 1  # the halfway frame the composites used
    assert spread(597, 3) == [99, 298, 497] and spread(2, 3) == [0, 1]
    recording = Recording(videos[0])
    assert recording.count == 5
    frame, scale = recording.frame(3)
    assert frame.shape == (HEIGHT, WIDTH, 3) and scale == 1 and abs(int(frame.mean()) - 120) <= 2
    small, scale = recording.frame(3, reduced=True)
    assert small.shape == (HEIGHT // 2, WIDTH // 2, 3) and scale == 2


def test_ramp_phases_follow_the_analysis_boundaries_and_temperature_bands(recordings, tmp_path):
    from core.ramp_phases import RampData, find_ramp_data
    composites = tmp_path / '2021 Data Analysis' / 'Composite Nest Images'
    composites.mkdir()
    assert find_ramp_data(composites) == recordings.ramp and find_ramp_data(tmp_path / 'elsewhere') is None
    ramp = RampData(recordings.ramp)
    phases = [ramp.phase_of(f'col_1-2021-06-07_{time}.mjpeg') for time in TIMES]
    assert [p.phase.key for p in phases] == ['upper_cooling', 'lower_cooling', 'lower_recovery', 'upper_recovery']
    assert [p.temperature for p in phases] == [25.0, 10.0, 12.0, 22.0]
    assert ramp.phase_of('col_1-2021-06-07_07-00-01.mjpeg').analysis_phase == 'before_ramp'
    assert ramp.phase_of('col_1-2021-06-07_16-00-01.mjpeg').analysis_phase == 'heating'
    assert ramp.phase_of('col_1-2021-06-08_09-00-01.mjpeg').analysis_phase is None  # not the ramp day
    flagged = ramp.phase_of('col_2-2021-06-07_13-00-01.mjpeg')
    assert flagged.analysis_phase == 'warming_unsplit' and flagged.temperature is None and flagged.phase is None
    assert not ramp.recovery_split(2) and ramp.recovery_split(1)
    assert ramp.is_ramp_day('col_1-2021-06-07-nest_image.png') and not ramp.is_ramp_day('col_1-2021-06-08-nest_image.png')
    assert not ramp.is_ramp_day('col_1-2021-06-07_08-00-01.png')  # a frame of the ramp day, not a composite


def wait_until(condition, timeout=5000):
    """Process events until condition() holds (PyQt6's QTest has no qWaitFor)."""
    waited = 0
    while not condition():
        if waited >= timeout:
            return False
        QTest.qWait(20)
        waited += 20
    return True


def _wait_for_recordings(win, count):
    assert wait_until(lambda: len(win.video_panes) == count
                      and all(p.recording is not None for p in win.video_panes), 5000)


def _wait_for_timelapse(pane, index):
    assert wait_until(lambda: pane.frame_index == index and pane.frame_label.text().endswith(f'({index + 1}/{len(pane.frames)})'))


def test_on_the_ramp_day_each_recording_view_starts_in_its_own_ramp_phase(window, recordings, monkeypatch):
    win, days = window
    found(monkeypatch, frames=recordings.frames, ramp=recordings.ramp)
    win.set_videos_folder(recordings.root)
    assert win.beside == 'videos' and not win.next_pane.isVisible()
    _wait_for_recordings(win, 4)
    assert [p.phase for p in win.video_panes] == ['upper_cooling', 'lower_cooling', 'lower_recovery', 'upper_recovery']
    assert [p.recording.path.stem[-8:] for p in win.video_panes] == list(TIMES)
    first = win.video_panes[0]
    assert first.choice.currentText() == '09:00:01  upper cooling  25.0 \N{DEGREE SIGN}C'
    assert first.phase_choice.currentText() == 'Upper cooling, 18\N{EN DASH}28 \N{DEGREE SIGN}C (1)'
    assert 'ramp day: upper cooling 1, lower cooling 1, lower recovery 1, upper recovery 1' in win.videos_status.text()
    assert first.frame_index == 1 and first.frame_label.text() == 'frame 2/5  (composite)'
    assert first.canvas.shapes is win.shapes and first.canvas.image_size == (WIDTH, HEIGHT)

    # Any view can show any recording of the day, stepping through them.
    first.set_phase('any')
    assert first.choice.count() == 4 and first.choice.currentIndex() == 2
    assert wait_until(lambda: first.recording is not None and first.recording.path.name.endswith('12-00-01.mjpeg'))
    first.earlier_button.click()
    assert wait_until(lambda: first.recording is not None and first.recording.path.name.endswith('11-00-01.mjpeg'))

    first.slider.setValue(4)
    assert first.frame_index == 4 and first.frame_label.text() == 'frame 5/5'
    first.composite_button.click()
    assert first.frame_index == 1
    first.play_button.setChecked(True)
    assert first.timer.isActive() and first.play_button.text() == 'Pause'
    first._advance()
    assert first.frame_index == 2 and first.canvas.pixmap_item.scale() == 2  # half size while playing
    first.play_button.setChecked(False)
    assert not first.timer.isActive() and first.canvas.pixmap_item.scale() == 1
    win.canvas.zoom_by(2)
    QApplication.processEvents()
    assert first.canvas.scale_factor() == pytest.approx(win.canvas.scale_factor())

    win.video_count.setValue(2)
    _wait_for_recordings(win, 2)
    assert [p.phase for p in win.video_panes] == ['upper_cooling', 'lower_cooling']

    assert not win.is_dirty()
    win.next_image()  # 2021-06-08 has no recordings or frames folder
    assert win.image == days[1]
    assert 'No recordings folder named col_1-2021-06-08' in win.videos_status.text()
    assert all(p.recording is None for p in win.video_panes)
    assert win.timelapse_pane.frame_label.text().startswith('No composite frames named col_1-2021-06-08')


def test_the_composite_timelapse_plays_the_days_frames(window, recordings, monkeypatch):
    win, _ = window
    found(monkeypatch, frames=recordings.frames, ramp=recordings.ramp)
    win.set_videos_folder(recordings.root)
    pane = win.timelapse_pane
    assert pane is not None and len(pane.frames) == 4
    _wait_for_timelapse(pane, 0)
    assert pane.frame_label.text() == '09:00:01  upper cooling  25.0 \N{DEGREE SIGN}C  (1/4)'
    assert pane.canvas.image_size == (WIDTH, HEIGHT) and pane.canvas.shapes is win.shapes
    pane.play_button.setChecked(True)
    assert pane.timer.isActive()
    assert wait_until(lambda: pane.frame_index >= 2)
    assert pane.canvas.pixmap_item.scale() == 4  # a quarter size while playing
    pane.play_button.setChecked(False)
    assert wait_until(lambda: pane.canvas.pixmap_item.scale() == 1)  # full size once paused
    pane.set_phase('lower_recovery')
    assert [f.name[-12:-4] for f in pane.frames] == ['12-00-01']
    _wait_for_timelapse(pane, 0)
    assert 'lower recovery  12.0' in pane.frame_label.text()
    win.timelapse_check.setChecked(False)
    assert win.timelapse_pane is None and len(win.video_panes) == 4


def test_skipping_through_the_timelapse_goes_straight_to_the_frame_asked_for(window, recordings, monkeypatch):
    """Each frame passed used to be queued for decoding: a drag across the day showed nothing for 20 s or more,
    and a click on the slider left a quarter-size frame on screen."""
    win, _ = window
    for minute in range(40):
        _image(recordings.stills / f'col_1-2021-06-07_13-{minute:02d}-01.png', 60 + minute)
    decoded = []
    decode = labeler._decode_frame

    def slow_decode(path, reduced):  # as slow, relative to the drag, as a 2021 frame read from a USB drive
        decoded.append((path.name, reduced))
        time.sleep(0.05)
        return decode(path, reduced)

    monkeypatch.setattr(labeler, '_decode_frame', slow_decode)
    found(monkeypatch, frames=recordings.frames, ramp=recordings.ramp)
    win.set_videos_folder(recordings.root)
    pane = win.timelapse_pane
    assert len(pane.frames) == 44
    _wait_for_timelapse(pane, 0)
    shown = []
    display = pane._display
    monkeypatch.setattr(pane, '_display', lambda index, *image: (shown.append(index), display(index, *image)))

    def full_size_at(index):
        return wait_until(lambda: pane.frame_index == index and pane.canvas.pixmap_item.scale() == 1
                          and pane._want is None and pane.slider.value() == index)

    # A drag decodes only the latest frame (showing those on the way), then the one let go on at full size.
    decoded.clear()
    pane.slider.setSliderDown(True)
    for value in range(1, 44):
        pane.slider.setSliderPosition(value)
        QTest.qWait(2)
    pane.slider.setSliderDown(False)
    assert full_size_at(43)
    assert len(decoded) < 10 and decoded[-1] == (pane.frames[43].name, False)
    # A click on the slider (or an arrow key or wheel step) goes to full size.
    pane.slider.setValue(20)
    assert full_size_at(20)
    # The step buttons go one frame at a time, from the frame being stepped to.
    for button in [pane.forward_button] * 3 + [pane.back_button]:
        button.click()
    assert full_size_at(22)
    pane.step(-1)
    assert full_size_at(21)
    # Playing, a click goes there first and plays on from it.
    pane.play_button.setChecked(True)
    assert wait_until(lambda: pane.frame_index >= 23)
    shown.clear()
    pane.slider.setValue(5)
    assert wait_until(lambda: len(shown) >= 3)
    assert shown[:3] == [5, 6, 7] and pane.timer.isActive()
    pane.play_button.setChecked(False)


def test_off_the_ramp_tables_recordings_spread_through_the_day(window, recordings, monkeypatch):
    win, _ = window
    win.timelapse_check.setChecked(False)
    win.video_count.setValue(2)
    win.set_videos_folder(recordings.root)
    _wait_for_recordings(win, 2)
    assert [p.phase for p in win.video_panes] == ['any', 'any']
    assert [p.choice.currentIndex() for p in win.video_panes] == [1, 3]
    assert 'ramp phases unavailable' in win.videos_status.text()


def test_leaving_recordings_stops_them(window, recordings, monkeypatch):
    win, _ = window
    found(monkeypatch, frames=recordings.frames, ramp=recordings.ramp)
    win.set_videos_folder(recordings.root)
    _wait_for_recordings(win, 4)
    win.play_all_button.setChecked(True)
    assert all(p.timer.isActive() for p in win._recording_panes())
    win.set_beside('both')
    assert not win.video_area.isVisible() and not any(p.timer.isActive() for p in win._recording_panes())
    assert win.previous_pane.isVisible() and win.next_pane.isVisible()


SEEN_IN_TIMELAPSE = [f'seen in timelapse {time} ({phase}, {temperature} \N{DEGREE SIGN}C)' for time, phase, temperature in (
    ('09:00:01', 'upper cooling', '25.0'), ('11:00:01', 'lower cooling', '10.0'),
    ('12:00:01', 'lower recovery', '12.0'), ('15:00:01', 'upper recovery', '22.0'))]


def test_points_are_placed_on_the_recordings_and_note_where_they_were_seen(window, recordings, monkeypatch):
    """Ejected larvae are seen in the recordings, not in the median composite, so points go on them too."""
    win, days = window
    found(monkeypatch, frames=recordings.frames, ramp=recordings.ramp)
    win.set_videos_folder(recordings.root)
    _wait_for_recordings(win, 4)
    lapse, video = win.timelapse_pane, win.video_panes[1]  # the timelapse, and lower cooling at 11:00:01
    _wait_for_timelapse(lapse, 0)
    for canvas in (lapse.canvas, video.canvas):
        canvas.fit_window()
    first, second, third = EJECTED_LARVAE_LABELS
    accept_label(monkeypatch, first)
    win.set_mode('point')
    assert lapse.canvas.mode == video.canvas.mode == 'point'

    # A click on the playing timelapse places the point there, stops at that frame and says which it is.
    lapse.play_button.setChecked(True)
    assert wait_until(lambda: lapse.frame_index >= 1)
    click(lapse.canvas, 330, 250)
    assert not lapse.timer.isActive() and lapse.play_button.text() == 'Play'
    point = win.shapes[4]
    assert (point['label'], point['shape_type']) == (first, 'point')
    assert abs(point['points'][0][0] - 330) < 2 and abs(point['points'][0][1] - 250) < 2  # the composite's pixel
    assert point['description'] == SEEN_IN_TIMELAPSE[lapse.frame_index]
    assert point['seen'] == parse_seen(point['description'])  # and as fields, for the table
    assert point['seen']['view'] == 'timelapse' and point['seen']['time'] == TIMES[lapse.frame_index].replace('-', ':')
    assert win.canvas.selected == lapse.canvas.selected == video.canvas.selected == [4]  # one selection

    # With the label taken from Labels, a video view adds its recording and frame instead.
    win.ask_label_action.setChecked(False)
    win.label_set.labels.append(second)
    win._fill_label_list()
    win.label_list.setCurrentItem(next(win.label_list.item(i) for i in range(win.label_list.count())
                                       if win.label_list.item(i).data(Qt.ItemDataRole.UserRole) == second))
    click(video.canvas, 60, 270)
    assert win.shapes[5]['label'] == second
    assert win.shapes[5]['description'] == 'seen in recording 11:00:01 frame 2/5 (lower cooling, 10.0 \N{DEGREE SIGN}C)'
    assert win.shapes[5]['seen'] == {'view': 'recording', 'time': '11:00:01', 'frame': 2, 'frames': 5,
                                     'phase': 'lower_cooling', 'analysis_phase': 'cooling', 'ambient_c': 10.0}

    # Other tools draw only on the composite: on a recording they pan.
    win.set_mode('circle')
    click(video.canvas, 300, 200)
    assert len(win.shapes) == 6

    # In edit mode a point is dragged, relabelled and deleted there; other shapes are left alone.
    win.set_mode('edit')
    press(video.canvas, 60, 270)
    move(video.canvas, 80, 260)
    release(video.canvas, 80, 260)
    assert abs(win.shapes[5]['points'][0][0] - 80) < 2 and win.canvas.selected == [5]
    press(video.canvas, 100, 100)  # the circle's centre: not picked on a recording, so this pans
    move(video.canvas, 130, 120)
    release(video.canvas, 130, 120)
    assert win.shapes[0]['points'] == DAY_ONE_SHAPES[0]['points'] and win.canvas.selected == []
    accept_label(monkeypatch, third)
    QTest.mouseDClick(video.canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                      _view_point(video.canvas, *win.shapes[5]['points'][0]))
    assert win.shapes[5]['label'] == third and win.canvas.selected == [5]
    win.delete_shapes()
    assert len(win.shapes) == 5 and video.canvas.selected == lapse.canvas.selected == []
    win.undo()
    assert len(win.shapes) == 6 and win.shapes[5]['label'] == third

    # Saved with the colony-day's map like any other point, and still out of the brood map.
    assert win.save()
    saved = read_nest_map(days[0])['shapes']
    assert [s['description'] for s in saved[4:]] == [point['description'], win.shapes[5]['description']]
    assert [s['seen'] for s in saved[4:]] == [point['seen'], win.shapes[5]['seen']]
    assert 'Ejected' not in csv_path(days[0]).read_text()
    # They are listed in the ejected-larvae table beside the colony folders.
    with open(days[0].parent.parent / 'ejected_larvae.csv', newline='') as handle:
        rows = list(csv.DictReader(handle))
    assert [[row[k] for k in ('time_point', 'label', 'seen_in', 'recording_time', 'frame', 'phase')] for row in rows] == [
        ['1', first, 'timelapse', point['seen']['time'], '', point['seen']['phase']],
        ['3', third, 'recording', '11:00:01', '2', 'lower_cooling']]


# --------------------------------------------------------------------------------------------- opening

def test_the_2021_folders_are_found_by_name(tmp_path):
    from core.nest_maps import find_nest_images_folder
    from core.nest_videos import find_frames_folder, find_recordings_folder
    assert find_nest_images_folder(tmp_path) is None
    composites = tmp_path / 'Desktop' / '2021 Data Analysis' / 'Composite Nest Images'
    composites.mkdir(parents=True)
    (tmp_path / 'Desktop' / '2021 Data Analysis' / 'old' / 'Composite Nest Images').mkdir(parents=True)
    assert find_nest_images_folder(tmp_path) == composites

    media = tmp_path / 'media' / 'someone'
    frames = media / '2648c11d' / '2021 Data Nest Images'
    frames.mkdir(parents=True)
    assert find_recordings_folder([media, tmp_path / 'not-mounted']) == frames
    videos = media / 'Expansion' / 'Spring_2021_low_elevation'
    videos.mkdir(parents=True)
    assert find_recordings_folder([media]) == videos  # videos before the halfway frames
    assert find_frames_folder([media]) == frames
    assert find_recordings_folder([tmp_path / 'nothing']) is None


def test_a_first_opening_finds_the_2021_data_and_later_ones_return_to_the_last_image(
        nest_folder, recordings, tmp_path, monkeypatch):
    settings = tmp_path / 'first.ini'
    monkeypatch.setattr(labeler, 'QSettings', lambda: QSettings(str(settings), QSettings.Format.IniFormat))
    root, days = nest_folder
    found(monkeypatch, images=root, videos=recordings.root, frames=recordings.frames, ramp=recordings.ramp)
    win = labeler.open_nest_map_labeler()
    try:
        assert win.folder == root and win.image == days[0]
        assert win.beside == 'videos' and win.recordings_root() == recordings.root
        _wait_for_recordings(win, 4)
        assert win.timelapse_pane is not None and len(win.timelapse_pane.frames) == 4
        assert QSettings(str(settings), QSettings.Format.IniFormat).value('nest_maps/videos_folder') is None
        assert win.ramp_only_check.isChecked() and win.image_list.item(2).isHidden()  # 06-09 is no ramp day
        win.ramp_only_check.setChecked(False)
        win.go_to(2, check=False)
        win.saved_signature = labeler.shapes_signature(win.shapes)
    finally:
        win.close()
    again = labeler.open_nest_map_labeler()
    try:
        assert again.image == days[2] and not again.ramp_only_check.isChecked()
        again.ramp_only_check.setChecked(True)  # the open image is no ramp day: go to the one that is
        assert again.image == days[0]
        again.saved_signature = labeler.shapes_signature(again.shapes)
    finally:
        again.close()


def test_ramp_days_only_lists_and_steps_through_each_colonys_ramp_day(nest_folder, recordings, tmp_path, monkeypatch):
    monkeypatch.setattr(labeler, 'QSettings', lambda: QSettings(str(tmp_path / 'r.ini'), QSettings.Format.IniFormat))
    root, days = nest_folder
    colony_2 = root / 'Colony_02'
    colony_2.mkdir()
    for day in ('06', '07'):  # colony 2 was ramped on 2021-06-07 as well
        _image(colony_2 / f'col_2-2021-06-{day}-nest_image.png', 60)
    ramp_frames = root / 'start_of_ramp_images'
    ramp_frames.mkdir()
    _image(ramp_frames / 'col_1-2021-06-07_08-00-01.png', 60)  # a single frame, not a composite
    found(monkeypatch, ramp=recordings.ramp)
    win = labeler.NestMapLabeler(root)
    try:
        names = [win.images[row].name for row in range(len(win.images)) if not win.image_list.item(row).isHidden()]
        assert names == ['col_1-2021-06-07-nest_image.png', 'col_2-2021-06-07-nest_image.png']
        assert win.image == days[0] and 'the ramp day)' in win.banner.text()
        assert not win.previous_action.isEnabled()
        win.next_image()  # past colony 1's other days, colony 2's day before, straight to its ramp day
        assert win.image.name == 'col_2-2021-06-07-nest_image.png'
        assert not win.next_action.isEnabled()
        win.saved_signature = labeler.shapes_signature(win.shapes)
        win.ramp_only_action.trigger()  # the View menu switch is the same switch
        assert not win.ramp_only_check.isChecked() and len([r for r in range(win.image_list.count())
                                                            if not win.image_list.item(r).isHidden()]) == 6
        win.previous_image()
        assert win.image.name == 'col_2-2021-06-06-nest_image.png'
        assert '; the ramp day was 2021-06-07' in win.banner.text()
        win.saved_signature = labeler.shapes_signature(win.shapes)
    finally:
        win.close()
    # Without ramp tables, every image is listed: the switch has nothing to go by.
    found(monkeypatch)
    plain = labeler.NestMapLabeler(root)
    try:
        plain.ramp_only_check.setChecked(True)
        assert not any(plain.image_list.item(r).isHidden() for r in range(plain.image_list.count()))
        plain.saved_signature = labeler.shapes_signature(plain.shapes)
    finally:
        plain.close()


def test_a_chosen_recordings_folder_on_a_disconnected_drive_is_reported(window, tmp_path):
    win, _ = window
    win.set_videos_folder(tmp_path / 'unplugged')
    assert win.recordings_root() is None
    assert 'is not available. Is its drive connected?' in win.videos_status.text()


def test_closing_or_resizing_while_recordings_open_is_safe(nest_folder, recordings, tmp_path, monkeypatch):
    """Recordings and frames still opening when their view or window goes away are dropped, not delivered."""
    app = APP
    monkeypatch.setattr(labeler, 'QSettings', lambda: QSettings(str(tmp_path / 's.ini'), QSettings.Format.IniFormat))
    found(monkeypatch, videos=recordings.root, frames=recordings.frames, ramp=recordings.ramp)
    for _ in range(5):
        win = labeler.NestMapLabeler(nest_folder[0])
        win.show()
        win.timelapse_check.setChecked(True)  # the last pass turned it off, and that is remembered
        win.video_count.setValue(6)
        win.timelapse_pane.set_playing(True)
        win.video_count.setValue(1)
        win.timelapse_check.setChecked(False)
        win.close()
        win.deleteLater()
        app.processEvents()
    QTest.qWait(300)  # every worker has finished; nothing was handed to a deleted view
    win = labeler.NestMapLabeler(nest_folder[0])
    _wait_for_recordings(win, 1)
    win.close()


# --------------------------------------------------------------------------------------------- projects

def _tree(folder):
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob('*') if p.is_file()}


def test_a_new_project_holds_checked_copies_and_leaves_the_originals_alone(nest_folder, recordings, tmp_path):
    from core.nest_map_project import (MANIFEST, CopyCancelled, NestMapProject, create_project, is_nest_map_project,
                                       verify_project)
    root, days = nest_folder
    before = _tree(root)
    times = {p: p.stat().st_mtime_ns for p in root.rglob('*') if p.is_file()}
    destination = tmp_path / 'projects' / '2021_vosnesenskii'
    destination.parent.mkdir()

    def cancel(done, total, relative):
        if done:
            raise CopyCancelled()
    with pytest.raises(CopyCancelled):
        create_project(destination, root, recordings.ramp, progress=cancel)
    assert list(destination.parent.iterdir()) == []  # nothing half-made is left

    project = create_project(destination, root, recordings.ramp, recordings.root, recordings.frames)
    assert is_nest_map_project(destination) and project.name == '2021_vosnesenskii'
    copied = _tree(project.images_folder)
    expected = {name: data for name, data in before.items() if not name.split('/')[-1].startswith('._')}
    assert copied == expected and len(copied) == len(before) - 2  # the two macOS ._ files are left out
    assert {p.name for p in project.ramp_folder.iterdir()} == {'ramp_metadata.csv', 'temperature_minutes.csv.gz'}
    assert project.images_folder / 'labelmerc' in project.images_folder.iterdir()
    original_json = json_path(days[0])
    copy_json = project.images_folder / original_json.relative_to(root)
    assert copy_json.stat().st_mtime_ns == original_json.stat().st_mtime_ns  # stale-CSV checks still hold
    assert stat.S_IMODE(copy_json.stat().st_mode) == 0o755
    rows = (destination / MANIFEST).read_text().splitlines()
    assert rows[0] == 'path,bytes,sha256,copied_from' and len(rows) == 1 + len(copied) + 2
    assert project.data['files_copied'] == len(copied) + 2 and len(project.data['not_copied']) == 2
    assert project.folder('recordings') == recordings.root and project.folder('frames') == recordings.frames
    readme = (destination / 'README.md').read_text()
    assert str(root) in readme and str(recordings.root) in readme and '2 file-system leftovers' in readme
    assert verify_project(destination) == []
    assert _tree(root) == before and {p: p.stat().st_mtime_ns for p in root.rglob('*') if p.is_file()} == times

    data = read_nest_map(copy_json.with_suffix('.png'))
    data['shapes'].pop()
    Saver().save(copy_json.with_suffix('.png'), data)
    problems = dict(verify_project(destination))
    assert problems[copy_json.relative_to(destination).as_posix()] == 'edited'
    assert _tree(root) == before
    with pytest.raises(FileExistsError):
        create_project(destination, root)
    with pytest.raises(ValueError):
        (tmp_path / 'other').mkdir()
        (tmp_path / 'other' / 'nest_map_project.json').write_text('{"kind": "something else"}')
        NestMapProject(tmp_path / 'other')


def test_the_labeler_works_inside_a_project(nest_folder, recordings, tmp_path, monkeypatch):
    from core.nest_map_project import NestMapProject, create_project
    root, days = nest_folder
    before = _tree(root)
    project = create_project(tmp_path / '2021_vosnesenskii', root, recordings.ramp,
                             recordings.root, recordings.frames)
    monkeypatch.setattr(labeler, 'QSettings', lambda: QSettings(str(tmp_path / 'p.ini'), QSettings.Format.IniFormat))
    found(monkeypatch)  # nothing found by name: everything must come from the project
    win = labeler.open_nest_map_labeler(project=project.root)
    try:
        assert win.project.root == project.root and win.folder == project.images_folder
        assert win.image == project.images_folder / days[0].relative_to(root)
        assert win.windowTitle().startswith('Nest Map Labeler - 2021_vosnesenskii - ')
        assert win._ramp_data is not None and win._ramp_data.folder == project.ramp_folder
        assert win.recordings_root() == recordings.root and win.frames_root() == recordings.frames
        _wait_for_recordings(win, 4)  # the ramp day's four phases, from the project's ramp tables
        win.shapes.pop()
        assert win.save()
        assert _tree(root) == before  # the save went into the project
        moved = tmp_path / 'moved recordings'
        moved.mkdir()
        win.set_videos_folder(moved)  # a folder choice belongs to the project
        assert NestMapProject(project.root).data['recordings'] == str(moved)
        assert QSettings(str(tmp_path / 'p.ini'), QSettings.Format.IniFormat).value('nest_maps/videos_folder') is None
    finally:
        win.close()
    again = labeler.open_nest_map_labeler()  # reopens the project where it was left
    try:
        assert again.project is not None and again.project.root == project.root
        again.open_folder(root)  # an outside folder: no longer the project
        assert again.project is None
        again.saved_signature = labeler.shapes_signature(again.shapes)
    finally:
        again.close()


def test_the_annotator_opens_a_nest_map_project_in_the_labeler(nest_folder, recordings, tmp_path):
    from core.nest_map_project import create_project
    from gui.main_window import MainWindow
    project = create_project(tmp_path / '2021_vosnesenskii', nest_folder[0], recordings.ramp)
    calls = []
    window = SimpleNamespace(add_recent_project=lambda path: calls.append(('recent', path)),
                             open_nest_map_labeler=lambda project=None: calls.append(('labeler', project)),
                             workflow=None)  # an annotation project would need it; this must not
    MainWindow.load_project(window, str(project.root))
    assert calls == [('recent', str(project.root)), ('labeler', str(project.root))]


def test_a_first_opening_goes_to_the_project_not_its_original(nest_folder, recordings, tmp_path, monkeypatch):
    from core.nest_map_project import create_project
    root, days = nest_folder
    projects = tmp_path / 'projects'
    projects.mkdir()
    project = create_project(projects / '2021_vosnesenskii', root, recordings.ramp)
    monkeypatch.setattr(labeler, 'QSettings', lambda: QSettings(str(tmp_path / 'f.ini'), QSettings.Format.IniFormat))
    found(monkeypatch, images=root)  # the original would be found by name
    win = labeler.open_nest_map_labeler(projects_dir=projects)
    try:
        assert win.project is not None and win.project.root == project.root
        win.open_folder(root)  # opening the original on purpose: said plainly
        assert win.project is None
        assert 'copied into the project 2021_vosnesenskii; edits here change the original' in win.banner.text()
        win.saved_signature = labeler.shapes_signature(win.shapes)
    finally:
        win.close()


def test_the_image_being_edited_has_its_own_shapes_switch(window):
    win, _ = window
    assert win.shapes_check.isChecked() and win.canvas.show_shapes
    win.shapes_check.setChecked(False)
    assert not win.canvas.show_shapes and not win.show_shapes_action.isChecked()
    win.show_shapes_action.trigger()  # Ctrl+H, View > Show Shapes: the same switch
    assert win.canvas.show_shapes and win.shapes_check.isChecked()


# --------------------------------------------------------------------------------------------- part-day composites

def test_median_composites_round_like_the_2021_ones(tmp_path):
    from core.nest_composites import gray_frame, median_composite
    frames = []
    for n, value in enumerate((10, 11, 13, 200)):  # median of 4: (11 + 13) / 2 = 12; of the first 2: 10.5 -> 10
        path = tmp_path / f'col_1-2021-06-07_0{n}-00-01.png'
        cv2.imwrite(str(path), np.full((40, 60, 3), value, np.uint8))
        frames.append(path)
    assert (median_composite(frames, band=7) == 12).all()
    assert (median_composite(frames[:2]) == 10).all() and (median_composite(frames[1:3]) == 12).all()  # ties to even
    colour = tmp_path / 'colour.png'
    cv2.imwrite(str(colour), np.dstack([np.full((4, 4), v, np.uint8) for v in (200, 50, 10)]))  # B, G, R
    assert gray_frame(colour)[0, 0] == round(0.299 * 200 + 0.587 * 50 + 0.114 * 10)  # RGB2GRAY on BGR, as in 2021


def _part_composite(nest_folder, recordings, tmp_path):
    from core.nest_composites import log_derived, make_part_composite
    from core.ramp_phases import RampData
    _image(recordings.stills / 'col_1-2021-06-07_07-00-01.png', 250)  # before the ramp: not part of it
    target, row = make_part_composite(nest_folder[1][0], recordings.stills, RampData(recordings.ramp),
                                      'cooling_recovery', scratch=tmp_path)
    log_derived(tmp_path, [row])
    return target, row


def test_a_cooling_and_recovery_composite_is_made_beside_its_day(nest_folder, recordings, tmp_path):
    from core.nest_maps import composite_part
    target, row = _part_composite(nest_folder, recordings, tmp_path)
    assert target == nest_folder[1][0].with_name('col_1-2021-06-07-cooling_recovery-nest_image.png')
    assert composite_part(target) == 'cooling_recovery' and not json_path(target).exists()
    assert row['frames'] == 4 and (row['first_frame'], row['last_frame']) == ('09:00:01', '15:00:01')
    assert cv2.imread(str(target), cv2.IMREAD_UNCHANGED).ndim == 2  # grey, like the 2021 composites
    log = (tmp_path / 'derived_composites.csv').read_text().splitlines()
    assert log[0].startswith('composite,colony,day,part,frames') and 'cooling_recovery' in log[1]
    assert neighbours(list_nest_images(nest_folder[0]), nest_folder[1][0]) == (None, nest_folder[1][1])
    assert target not in list_nest_images(nest_folder[0])  # a background for its day, not an image to label
    from core.nest_maps import part_composite
    assert part_composite(nest_folder[1][0], 'cooling_recovery') == target
    assert part_composite(nest_folder[1][1], 'cooling_recovery') is None


def _pixel(canvas, x, y):
    """The grey level the canvas shows at an image point."""
    image = canvas.pixmap_item.pixmap().toImage()
    scale = canvas.pixmap_item.scale()
    return image.pixelColor(int(x / scale), int(y / scale)).red()


def test_both_composites_of_a_day_sit_behind_the_same_labels(nest_folder, recordings, tmp_path, monkeypatch):
    target, _ = _part_composite(nest_folder, recordings, tmp_path)
    root, days = nest_folder
    whole = cv2.imread(str(days[0]), cv2.IMREAD_GRAYSCALE)
    part = cv2.imread(str(target), cv2.IMREAD_GRAYSCALE)
    assert whole[150, 300] != part[150, 300]
    original = json_path(days[0]).read_bytes()
    monkeypatch.setattr(labeler, 'QSettings', lambda: QSettings(str(tmp_path / 'c.ini'), QSettings.Format.IniFormat))
    found(monkeypatch, videos=recordings.root, frames=recordings.frames, ramp=recordings.ramp)
    win = labeler.NestMapLabeler(root)
    try:
        listed = [win.images[r].name for r in range(win.image_list.count()) if not win.image_list.item(r).isHidden()]
        assert listed == ['col_1-2021-06-07-nest_image.png'] and target not in win.images  # one image per colony-day
        assert win.image == days[0] and win.background_part() is None
        assert _pixel(win.canvas, 300, 150) == whole[150, 300]
        lapse = win.timelapse_pane
        assert wait_until(lambda: lapse.phase_choice.currentData() == 'any') and len(lapse.frames) == 5

        shapes = labeler.shapes_signature(win.shapes)
        win.background_action.trigger()  # B
        assert win.background_part() == 'cooling_recovery' and win.background_choice.currentText() == 'Cooling and recovery'
        assert _pixel(win.canvas, 300, 150) == part[150, 300]
        assert labeler.shapes_signature(win.shapes) == shapes and not win.is_dirty()  # the same labels on top
        assert 'shown behind the labels: the cooling and recovery composite' in win.banner.text()
        assert lapse.phase_choice.currentData() == 'cooling_recovery' and len(lapse.frames) == 4  # its own frames
        lapse.set_phase('any')  # the whole day's timelapse is still one choice away
        assert len(lapse.frames) == 5

        win.shapes.pop()
        assert win.save()
        saved = json.loads(json_path(days[0]).read_text())
        assert saved['imagePath'] == days[0].name and saved['imageData'] == json.loads(original)['imageData']
        assert not json_path(target).exists()

        win.ramp_only_check.setChecked(False)
        win.next_image()  # 2021-06-08 has no cooling-and-recovery composite: its whole-day one is shown
        assert win.image == days[1] and win.background_part() is None
        assert not win.background_choice.model().item(1).isEnabled()
        assert win.background_choice.currentText() == 'Whole day'  # what is shown, not what is preferred
        win.saved_signature = labeler.shapes_signature(win.shapes)
        win.previous_image()  # the choice is kept for days that have both
        assert win.background_part() == 'cooling_recovery' and _pixel(win.canvas, 300, 150) == part[150, 300]
        win.switch_background()
        assert win.background_part() is None and lapse.phase_choice.currentData() == 'any'
        win.saved_signature = labeler.shapes_signature(win.shapes)
    finally:
        win.close()


# --------------------------------------------------------------------------------------------- views in step

def _state(canvas):
    scale, centre = canvas.view_state()
    return round(scale, 6), round(centre.x()), round(centre.y())


def _drag(canvas, dx, dy):
    start = canvas.viewport().rect().center()
    QTest.mousePress(canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, start)
    QTest.mouseMove(canvas.viewport(), start + QPoint(dx, dy))
    QTest.mouseRelease(canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, start + QPoint(dx, dy))


def test_moving_any_view_moves_the_others(window):
    win, days = window
    win.go_to(1, check=False)  # the middle day: a day before and a day after beside it
    win.set_beside('both')
    QApplication.processEvents()
    assert win.previous_pane.image == days[0] and win.next_pane.image == days[2]
    side = win.next_pane.canvas
    side.zoom_by(3)  # zoom the view beside the image, not the image
    QApplication.processEvents()
    assert _state(win.canvas)[0] == _state(side)[0] == _state(win.previous_pane.canvas)[0]
    before = _state(win.canvas)
    _drag(side, -60, -40)  # pan it
    assert _state(win.canvas) != before
    assert _state(win.canvas)[1:] == _state(side)[1:] == _state(win.previous_pane.canvas)[1:]
    _drag(win.canvas, 50, 30)  # and the other way round still works
    assert _state(side)[1:] == _state(win.canvas)[1:]
    win.sync_action.setChecked(False)  # out of step: each view on its own
    alone = _state(win.canvas)
    side.zoom_by(2)
    assert _state(win.canvas) == alone


def test_a_playing_timelapse_keeps_where_it_was_moved_to(window, recordings, monkeypatch):
    win, _ = window
    found(monkeypatch, frames=recordings.frames, ramp=recordings.ramp)
    win.set_videos_folder(recordings.root)
    _wait_for_recordings(win, 4)
    lapse = win.timelapse_pane
    assert wait_until(lambda: lapse.frame_label.text().endswith('(1/4)'))
    lapse.canvas.zoom_by(3)
    _drag(lapse.canvas, -40, -25)
    moved = _state(lapse.canvas)
    assert _state(win.canvas)[1:] == moved[1:]  # the image being edited followed the timelapse
    lapse.play_button.setChecked(True)
    assert wait_until(lambda: lapse.frame_index >= 3)
    assert _state(lapse.canvas) == moved  # frames changed under it; the view did not snap back
    _drag(lapse.canvas, 30, 20)  # moving it while it plays
    playing = _state(lapse.canvas)
    assert wait_until(lambda: lapse.frame_index == 1)  # it has looped round to frame 2
    assert _state(lapse.canvas) == playing
    lapse.play_button.setChecked(False)
    # A recording opening in another view takes the shared view without moving the others.
    shared = _state(win.canvas)
    win.video_panes[0].set_phase('any', 0)
    assert wait_until(lambda: win.video_panes[0].recording is not None)
    assert _state(win.canvas) == shared and _state(win.video_panes[0].canvas) == shared
