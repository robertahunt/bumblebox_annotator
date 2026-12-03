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
    assert table.horizontalHeaderItem(3).text() == 'Saved model (epoch 2)'
    assert rows['Class (confidence) loss, validation'] == ['0.4100', '0.3900 (epoch 2)', '0.3900']
    assert rows['Box mAP50'] == ['0.9900', '0.9900 (epoch 3)', '0.9700']
    assert rows['Fitness (picks the saved model)'] == ['1.3500', '1.3700 (epoch 2)', '1.3700']

    log = dialog.log_text.toPlainText()
    assert 'Loss (training / validation): box 0.8000 / 0.8500, mask 1.2000 / 1.3000, class 0.4000 / 0.3900' in log
    assert 'Box: mAP50 0.9900, mAP50-95 0.7500, Precision 0.9600, Recall 0.9300, Recall at conf 0.5 0.8' in log
    assert 'Saved model (best.pt): epoch 2, new best (fitness 1.3700)' in log
    assert 'Saved model (best.pt): epoch 2; 1 epoch without improvement, training stops at 100' in log


def test_equal_fitness_replaces_the_saved_model_as_ultralytics_does(app):
    dialog = TrainingProgressDialog()
    dialog.on_progress_update(1, 3, native_report(1, 0.9, 0.9))
    dialog.on_progress_update(2, 3, native_report(2, 0.9, 0.9))
    assert dialog.saved_epoch == 2
    assert 'epoch 2, same fitness as the best before (0.9000), so best.pt is replaced' in dialog.log_text.toPlainText()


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
