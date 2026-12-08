"""Every loss and validation score of each training epoch reaches the training window."""
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt6.QtWidgets import QApplication

from gui.training_dialog import PANELS, TrainingProgressDialog
from training.epoch_metrics import EpochReporter, epoch_report, final_metrics, recall_at_confidence


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


def curve_metric(recall_by_class):
    """A stand-in for an Ultralytics Metric: recall falls linearly from 1 to 0 across the confidence grid."""
    grid = np.linspace(0, 1, 1000)
    return SimpleNamespace(px=grid, r_curve=np.array([top * (1 - grid) for top in recall_by_class]))


class Trainer(SimpleNamespace):
    def label_loss_items(self, loss_items, prefix='train'):
        names = ('box_loss', 'seg_loss', 'cls_loss', 'dfl_loss', 'sem_loss')
        return {f'{prefix}/{name}': round(float(value), 5) for name, value in zip(names, loss_items)}


def trainer(epoch, fitness, best_fitness, metrics=None, box=0.8, mask=0.6):
    return Trainer(
        epoch=epoch - 1, epochs=300, tloss=np.array([0.8, 1.2, 0.4, 1.0, 0.0]), fitness=np.float64(fitness),
        best_fitness=best_fitness, stopper=SimpleNamespace(patience=100), stop=False,
        metrics=metrics if metrics is not None else {
            'metrics/precision(B)': 0.96, 'metrics/recall(B)': 0.93, 'metrics/mAP50(B)': 0.97,
            'metrics/mAP50-95(B)': 0.75, 'metrics/precision(M)': 0.95, 'metrics/recall(M)': 0.92,
            'metrics/mAP50(M)': 0.96, 'metrics/mAP50-95(M)': 0.62, 'val/box_loss': 0.85, 'val/seg_loss': 1.3,
            'val/cls_loss': 0.41, 'val/dfl_loss': 1.07, 'val/sem_loss': 0.0},
        validator=SimpleNamespace(metrics=SimpleNamespace(box=curve_metric([box / 0.5]), seg=curve_metric([mask / 0.5]))),
    )


class Worker:
    def __init__(self):
        self.should_stop = False
        self.sent = []
        self.progress_update = SimpleNamespace(emit=lambda *args: self.sent.append(args))


def native_report(epoch, fitness, best_fitness, **changes):
    report = epoch_report(trainer(epoch, fitness, best_fitness))
    report.update(changes)
    return report


def test_recall_at_confidence_reads_the_recall_curve_and_averages_classes():
    assert recall_at_confidence(curve_metric([0.9])) == pytest.approx(0.45, abs=1e-3)
    assert recall_at_confidence(curve_metric([0.9, 0.5])) == pytest.approx(0.35, abs=1e-3)
    assert recall_at_confidence(SimpleNamespace(px=[], r_curve=[])) is None
    assert recall_at_confidence(None) is None


def test_an_epoch_report_has_every_loss_score_and_the_saved_model_bookkeeping():
    report = epoch_report(trainer(5, 1.37, 1.37))
    assert report['train/box_loss'] == 0.8 and report['train/seg_loss'] == 1.2
    assert report['val/cls_loss'] == 0.41 and report['metrics/mAP50-95(M)'] == 0.62
    assert report['metrics/recall_conf0.5(B)'] == pytest.approx(0.8, abs=1e-3)
    assert report['metrics/recall_conf0.5(M)'] == pytest.approx(0.6, abs=1e-3)
    assert report['fitness'] == report['best_fitness'] == 1.37
    assert report['patience'] == 100
    assert all(isinstance(value, float) for value in report.values())


def test_each_epoch_is_sent_once_and_the_last_check_of_the_saved_model_is_kept_apart():
    worker = Worker()
    reporter = EpochReporter(worker)
    for epoch in (1, 2):
        run = trainer(epoch, 1.0 + epoch, 1.0 + epoch)
        reporter.on_train_epoch_end(run)
        reporter.on_fit_epoch_end(run)
    assert [(epoch, total) for epoch, total, _ in worker.sent] == [(1, 300), (2, 300)]
    # After the last epoch Ultralytics validates best.pt and calls the same callback again
    final = trainer(2, 3.0, 3.0, metrics={'metrics/mAP50(B)': 0.98, 'metrics/mAP50-95(M)': 0.64})
    reporter.on_fit_epoch_end(final)
    assert len(worker.sent) == 2
    assert final_metrics(reporter.saved_model) == {
        'Box mAP50': 0.98, 'Box recall at confidence 0.5': pytest.approx(0.8, abs=1e-3),
        'Mask mAP50-95': 0.64, 'Mask recall at confidence 0.5': pytest.approx(0.6, abs=1e-3)}


def test_stopping_ends_the_epoch_without_a_report():
    worker = Worker()
    reporter = EpochReporter(worker)
    run = trainer(1, 1.0, 1.0)
    worker.should_stop = True
    reporter.on_train_epoch_end(run)
    reporter.on_fit_epoch_end(run)
    assert run.stop is True and worker.sent == []


def test_the_window_plots_every_value_lists_bests_and_marks_the_saved_model(app):
    dialog = TrainingProgressDialog()
    dialog.on_progress_update(1, 300, native_report(1, 1.30, 1.30))
    dialog.on_progress_update(2, 300, native_report(2, 1.37, 1.37, **{'val/cls_loss': 0.39}))
    dialog.on_progress_update(3, 300, native_report(3, 1.35, 1.37, **{'metrics/mAP50(B)': 0.99}))

    titles = [axis.get_title() for axis in dialog.figure.axes]
    assert titles == ['Box loss', 'Mask loss', 'Class (confidence) loss', 'Box edge (DFL) loss',
                      'Box mAP (validation)', 'Box precision and recall (validation)',
                      'Mask mAP (validation, full-size masks)',
                      'Mask precision and recall (validation, full-size masks)']
    box_scores = dialog.figure.axes[5]
    assert [line.get_label() for line in box_scores.get_lines()][:3] == ['Precision', 'Recall', 'Recall at conf 0.5']
    assert list(box_scores.get_lines()[0].get_xdata()) == [1, 2, 3]

    table = dialog.metrics_table
    rows = {table.item(row, 0).text(): [table.item(row, c).text() for c in (1, 2, 3)] for row in range(table.rowCount())}
    assert len(rows) == 19  # 8 losses, 10 scores, fitness; the unused sem_loss and the bookkeeping are left out
    assert table.horizontalHeaderItem(1).text() == 'Epoch 3'
    assert table.horizontalHeaderItem(3).text() == 'best.pt (epoch 2)'
    assert table.isColumnHidden(4)  # no PQ from this trainer, so no best_pq.pt column
    assert rows['Class (confidence) loss, validation'] == ['0.4100', '0.3900 (epoch 2)', '0.3900']
    assert rows['Box mAP50'] == ['0.9900', '0.9900 (epoch 3)', '0.9700']
    assert rows['Fitness (picks best.pt)'] == ['1.3500', '1.3700 (epoch 2)', '1.3700']

    log = dialog.log_text.toPlainText()
    assert 'Loss (training / validation): box 0.8000 / 0.8500, mask 1.2000 / 1.3000, class 0.4000 / 0.3900' in log
    assert 'Box: mAP50 0.9900, mAP50-95 0.7500, Precision 0.9600, Recall 0.9300, Recall at conf 0.5 0.8' in log
    assert 'best.pt: epoch 2, new best (fitness 1.3700)' in log
    assert 'best.pt: epoch 2; 1 epoch without a higher fitness' in log
    assert 'Early stopping: 1 of 100 epochs in which mAP fitness did not improve' in log


def test_equal_fitness_replaces_the_saved_model_as_ultralytics_does(app):
    dialog = TrainingProgressDialog()
    dialog.on_progress_update(1, 3, native_report(1, 0.9, 0.9))
    dialog.on_progress_update(2, 3, native_report(2, 0.9, 0.9))
    assert dialog.saved_epoch == 2
    assert 'best.pt: epoch 2, same fitness as the best before (0.9000), so best.pt is replaced' in \
        dialog.log_text.toPlainText()


def pq_report(epoch, fitness, best_fitness, pq, best_pq, waited, **changes):
    """A raster trainer's report: Ultralytics' values plus PQ at the app's settings and the bookkeeping."""
    return native_report(epoch, fitness, best_fitness, **{
        'metrics/PQ(M)': pq, 'metrics/SQ(M)': 0.8, 'metrics/RQ(M)': pq / 0.8,
        'metrics/found_conf0.5(M)': 120.0, 'metrics/false_conf0.5(M)': 9.0 - epoch,
        'metrics/missed_conf0.5(M)': 14.0, 'best_pq': best_pq, 'waited': waited,
        'checkpoint_bytes': 438e6 + epoch * 48e6, 'snapshot_count': float(epoch // 2), **changes})


def test_the_window_charts_pq_and_says_which_epoch_each_best_came_from(app):
    dialog = TrainingProgressDialog()
    dialog.on_progress_update(1, 50, pq_report(1, 1.30, 1.30, 0.50, 0.50, 0))
    dialog.on_progress_update(2, 50, pq_report(2, 1.37, 1.37, 0.48, 0.50, 0))
    dialog.on_progress_update(3, 50, pq_report(3, 1.35, 1.37, 0.56, 0.56, 0))
    dialog.on_progress_update(4, 50, pq_report(4, 1.33, 1.37, 0.55, 0.56, 1))

    titles = [axis.get_title() for axis in dialog.figure.axes]
    assert titles[-2:] == ['Panoptic quality (validation, full-size masks, at conf 0.5)',
                           'Objects at conf 0.5 (validation)']
    assert [line.get_label() for line in dialog.figure.axes[-2].get_lines()][:3] == ['PQ', 'SQ', 'RQ']
    # Dotted line at best.pt's epoch, dash-dot at best_pq.pt's, on every chart
    marks = [(line.get_xdata()[0], line.get_linestyle()) for line in dialog.figure.axes[0].get_lines()[2:]]
    assert marks == [(2, ':'), (3, '-.')]
    assert dialog.figure._suptitle.get_text() == (
        'Dotted line: best.pt (mAP fitness), epoch 2. Dash-dot line: best_pq.pt (PQ), epoch 3')

    table = dialog.metrics_table
    assert table.horizontalHeaderItem(3).text() == 'best.pt (epoch 2)'
    assert table.horizontalHeaderItem(4).text() == 'best_pq.pt (epoch 3)'
    assert not table.isColumnHidden(4)
    rows = {table.item(row, 0).text(): [table.item(row, c).text() for c in (1, 2, 3, 4)]
            for row in range(table.rowCount())}
    assert rows['PQ (picks best_pq.pt)'] == ['0.5500', '0.5600 (epoch 3)', '0.4800', '0.5600']
    assert rows['False at conf 0.5'] == ['5', '5 (epoch 4)', '7', '6']  # fewer is better; counts as counts
    assert dialog.space_label.text() == (
        'Checkpoints in this run: 630 MB (last.pt, best.pt, best_pq.pt and 2 weights-only snapshots)')

    log = dialog.log_text.toPlainText()
    assert 'At conf 0.5: PQ 0.5600, SQ 0.8000, RQ 0.7000, Found 120, False 6, Missed 14' in log
    assert 'best_pq.pt: epoch 3, new best (PQ 0.5600)' in log
    assert 'best.pt: epoch 2; 2 epochs without a higher fitness' in log
    assert 'best_pq.pt: epoch 3; 1 epoch without a higher PQ' in log
    assert 'Early stopping: 1 of 100 epochs in which neither mAP fitness nor PQ improved' in log


def test_the_window_counts_objects_on_box_only_frames(app, tmp_path):
    from training.epoch_metrics import BOX_ONLY_FALSE_KEY, BOX_ONLY_FOUND_KEY, BOX_ONLY_MISSED_KEY
    from training.precision import atomic_write
    from training.saved_models import SavedModels, comparison_text

    dialog = TrainingProgressDialog()
    for epoch, found in ((1, 2350.0), (2, 2372.0)):
        dialog.on_progress_update(epoch, 50, pq_report(epoch, 1.3, 1.3, 0.5, 0.5, 0, **{
            BOX_ONLY_FOUND_KEY: found, BOX_ONLY_FALSE_KEY: 70.0 - epoch * 4, BOX_ONLY_MISSED_KEY: 2514 - found}))
    titles = [axis.get_title() for axis in dialog.figure.axes]
    assert titles[-1] == 'Objects at conf 0.5 on box-only frames (validation)'
    table = dialog.metrics_table
    rows = {table.item(row, 0).text(): (table.item(row, 1).text(), table.item(row, 2).text(),
                                        table.item(row, 0).toolTip()) for row in range(table.rowCount())}
    assert rows['Found at conf 0.5, box-only frames'][:2] == ('2372', '2372 (epoch 2)')
    assert rows['False at conf 0.5, box-only frames'][:2] == ('62', '62 (epoch 2)')  # fewer is better
    assert 'do not choose best.pt' in rows['Missed at conf 0.5, box-only frames'][2]
    assert 'Box-only frames at conf 0.5: Found 2372, False 62, Missed 142' in dialog.log_text.toPlainText()

    record = SavedModels(tmp_path / 'weights')
    record.record('best.pt', 2, {'fitness': 1.3, BOX_ONLY_FOUND_KEY: 2372.0, BOX_ONLY_FALSE_KEY: 62.0}, 146e6)
    record.write(atomic_write)
    header = comparison_text(record.models).splitlines()[0]
    assert header.split()[-7:] == ['Missed', 'Found', '(boxes', 'only)', 'False', '(boxes', 'only)']
    without = SavedModels(tmp_path / 'other')
    without.record('best.pt', 2, {'fitness': 1.3}, 146e6)
    assert 'boxes only' not in comparison_text(without.models)  # a run without box-only frames


def test_the_end_of_training_lists_the_saved_models_side_by_side(app, tmp_path):
    from training.saved_models import SavedModels, write_comparison
    from training.precision import atomic_write

    weights = tmp_path / 'run' / 'weights'
    record = SavedModels(weights)
    for name, epoch, fitness, pq in (('best.pt', 12, 1.31, 0.62), ('best_pq.pt', 18, 1.29, 0.66),
                                     ('snapshot_epoch010.pt', 10, 1.2, 0.6), ('last.pt', 25, 1.25, 0.64)):
        record.record(name, epoch, {'fitness': fitness, 'metrics/PQ(M)': pq, 'metrics/found_conf0.5(M)': 120.0,
                                    'metrics/false_conf0.5(M)': 8.0}, 146e6 if 'snapshot' not in name else 48e6,
                      colonies={'colony 12': {'PQ': pq - 0.1}, 'colony 36': {'PQ': pq + 0.1}})
    record.write(atomic_write)
    write_comparison(weights.parent, record.models, atomic_write)
    dialog = TrainingProgressDialog()
    dialog.on_training_complete(str(weights / 'best.pt'), {'Mask PQ': 0.62})
    log = dialog.log_text.toPlainText()
    lines = log.splitlines()
    header = next(line for line in lines if line.startswith('File'))
    assert header.split() == ['File', 'Epoch', 'Size', '(MB)', 'Box', 'mAP50-95', 'Mask', 'mAP50-95', 'Fitness',
                              'PQ', 'SQ', 'RQ', 'Found', 'False', 'Missed']
    order = [line.split()[0] for line in lines[lines.index(header) + 1:lines.index(header) + 5]]
    assert order == ['best.pt', 'best_pq.pt', 'snapshot_epoch010.pt', 'last.pt']
    assert lines[lines.index(header) + 2].split()[:3] == ['best_pq.pt', '18', '146.0']
    assert 'model_comparison.csv, with PQ for each colony' in log


def test_after_training_the_user_can_load_best_pq_pt_instead(app, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QMessageBox
    from gui.training_dialog import choose_model_to_load
    from training.precision import atomic_write
    from training.saved_models import SavedModels

    weights = tmp_path / 'weights'
    weights.mkdir()
    best = weights / 'best.pt'
    record = SavedModels(weights)
    for name, epoch in (('best.pt', 12), ('best_pq.pt', 18)):
        (weights / name).write_bytes(b'x')
        record.record(name, epoch, {'fitness': 1.3, 'metrics/PQ(M)': 0.6}, 1)
    record.write(atomic_write)

    shown = []

    def answer(label):
        def exec_(box):
            shown.append([button.text() for button in box.buttons()])
            next(button for button in box.buttons() if button.text().startswith(label)).click()
        return exec_

    for label, expected in (('Load best.pt', str(best)), ('Load best_pq.pt', str(weights / 'best_pq.pt')),
                            ("Don't", None)):
        monkeypatch.setattr(QMessageBox, 'exec', answer(label))
        assert choose_model_to_load(None, 'Training Complete', 'Load it?', str(best)) == expected
    assert 'Load best.pt (epoch 12)' in shown[0] and 'Load best_pq.pt (epoch 18)' in shown[0]

    # Without a different best_pq.pt, the question stays Yes / No for best.pt
    record.record('best_pq.pt', 12, {}, 1)
    record.write(atomic_write)
    monkeypatch.setattr(QMessageBox, 'question', lambda *args: QMessageBox.StandardButton.Yes)
    assert choose_model_to_load(None, 'Training Complete', 'Load it?', str(best)) == str(best)


def test_a_box_model_gets_no_mask_charts(app):
    dialog = TrainingProgressDialog()
    report = {name: value for name, value in native_report(1, 0.7, 0.7).items()
              if '(M)' not in name and 'seg_loss' not in name}
    dialog.on_progress_update(1, 50, report)
    assert [axis.get_title() for axis in dialog.figure.axes] == [
        'Box loss', 'Class (confidence) loss', 'Box edge (DFL) loss', 'Box mAP (validation)',
        'Box precision and recall (validation)']


def test_other_trainings_keep_their_charts_and_one_line_log(app):
    focused = TrainingProgressDialog(instance_focused=True)
    focused.on_progress_update(4, 100, {'train_loss': 1.5, 'Mask_IoU@0.5': 0.8, 'Mask_IoU@0.5:0.95': 0.5,
                                        'Box_IoU@0.5': 0.9, 'Box_IoU@0.5:0.95': 0.6})
    assert [axis.get_title() for axis in focused.figure.axes] == ['Loss', 'Validation mask IoU', 'Validation box IoU']
    assert focused.log_text.toPlainText().endswith('Epoch 4/100 - Loss: 1.5000 - Mask IoU@0.5: 0.8000')
    # Instance-focused training also scores PQ; its report does not say which epoch is best_pq.pt, so the
    # window applies the trainer's rule (the highest PQ so far, a later equal one replacing it)
    for epoch, pq in ((5, 0.4), (6, 0.5), (7, 0.45), (8, 0.5)):
        focused.on_progress_update(epoch, 100, {'train_loss': 1.4, 'Mask_IoU@0.5': 0.8, 'metrics/PQ(M)': pq})
    assert focused.pq_epoch == 8
    assert focused.log_text.toPlainText().endswith('Mask IoU@0.5: 0.8000 - PQ at conf 0.5: 0.5000')

    sam2 = TrainingProgressDialog()
    for step, val_loss in ((10, None), (20, 0.7)):  # SAM2 sends no validation loss between its checks
        sam2.on_progress_update(step, 1000, {'train_loss': 1.0 / step, 'val_loss': val_loss, 'loss': 0.5,
                                             'mean_iou': 0.6, 'learning_rate': 1e-4})
    assert [axis.get_title() for axis in sam2.figure.axes] == ['Loss']
    labels = [sam2.metrics_table.item(row, 0).text() for row in range(sam2.metrics_table.rowCount())]
    assert labels == ['Loss, training', 'Loss, validation', 'loss', 'mean_iou', 'learning_rate']
    assert sam2.metrics_table.item(4, 2).text() == ''  # no "best" learning rate


def test_every_charted_value_has_a_place(app):
    keys = [line.key for panel in PANELS for line in panel.lines]
    assert len(keys) == len(set(keys))
