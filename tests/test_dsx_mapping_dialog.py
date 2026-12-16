"""Mapping-dialog interactions using synthetic DSX records, never a device."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from threading import Event
import time

import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QPointF, Qt, QTimer
from PySide6.QtGui import QImage, QMouseEvent
from PySide6.QtTest import QTest

import fdm.ui.dsx_mapping_dialog as ui
from fdm.ui.dsx_mapping_dialog import DSXMappingDialog, MappingImageView
from test_dsx_mapping_io import experiment


def wait_for(app, predicate, timeout=10):
    end = time.monotonic()+timeout
    while not predicate() and time.monotonic() < end:
        app.processEvents(); QTest.qWait(2)
    assert predicate(), 'Mapping dialog background operation did not complete'


@pytest.fixture
def dialog(desktop_application):
    window = DSXMappingDialog(); window.show()
    yield window
    window.request_cancel()
    wait_for(desktop_application, lambda: not window.is_running())
    window.close(); window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def complete(window, app):
    wait_for(app, lambda: not window.is_running())


def load(window, app, path):
    assert window.load_input(path); complete(window, app)
    assert window._input_path == path.resolve(), window.statusLabel.text()


def analyze(window, app, path):
    load(window, app, path)
    assert window.start_analysis(); complete(window, app)
    assert window._report is not None, window.statusLabel.text()


@pytest.mark.parametrize('widget_size,image_size', [((520,310),(1200,800)), ((500,400),(240,600)), ((720,280),(128,128))])
def test_original_pixel_centres_survive_fit_zoom_pan_and_letterbox(widget_size,image_size,desktop_application):
    view = MappingImageView(); view.resize(*widget_size)
    image = QImage(*image_size, QImage.Format.Format_RGB888); image.fill(Qt.GlobalColor.gray)
    view.set_image(image); view.show(); desktop_application.processEvents()
    point = (image_size[0]*.37, image_size[1]*.42)
    for scale in (None, 1., 1.25, 1.5, .3):
        view._zoom = scale; view._pan = QPointF(7.5,-3.25)
        widget = view.widget_point(point)
        # Only hit-test samples that are actually visible at this magnification.
        if view.rect().contains(widget.toPoint()):
            np.testing.assert_allclose(view.image_point(widget), point, rtol=0, atol=1e-9)
    view.fit_to_view(); rect = view.image_rect()
    assert view.image_point(QPointF(rect.left()-1,rect.center().y())) is None
    assert view.image_point(QPointF(rect.center().x(),rect.top()-1)) is None
    captured = []; view.pointSelected.connect(captured.append)
    widget = view.widget_point(point)
    event = QMouseEvent(QEvent.Type.MouseButtonPress, widget, view.mapToGlobal(widget.toPoint()),
                        Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    QCoreApplication.sendEvent(view,event)
    np.testing.assert_allclose(captured[-1],point,rtol=0,atol=1e-9)
    for zoom in (None, .653333333333, 1.25, 1.5):
        view._zoom=zoom; view._pan=QPointF()
        for corner in ((0.,0.),(image_size[0]-1.,0.),(0.,image_size[1]-1.),(image_size[0]-1.,image_size[1]-1.)):
            np.testing.assert_allclose(view.image_point(view.widget_point(corner)),corner,rtol=0,atol=1e-9)
    view.close(); view.deleteLater()


def test_empty_template_requires_explicit_scope_and_never_invents_positions(dialog,desktop_application,tmp_path):
    assert not dialog.write_template(tmp_path/'no-scope.json')
    dialog.scopeCombo.setCurrentIndex(dialog.scopeCombo.findData('simulation'))
    assert dialog.write_template(tmp_path/'blank.json'); complete(dialog,desktop_application)
    data = json.loads((tmp_path/'blank.json').read_text())
    assert data['source_scope']=='simulation' and data['template_only']
    assert all(set(row['recorded_position_um'].values())=={''} for row in data['frames'])
    assert all(row['target_position_um'] is None and row['capture_id']=='' and row['acquisition_identity']=='' for row in data['frames'])
    assert all(p['a_xy_px']==p['b_xy_px']==[] for p in data['training_marks'].values())
    assert dialog._input_path is None  # Writing a blank template does not replace current input.
    load(dialog,desktop_application,tmp_path/'blank.json')
    assert not dialog.start_analysis() and '模板' in dialog.statusLabel.text()


def test_load_analyze_publish_real_container_fixture_no_source_or_settings_changes(dialog,desktop_application,tmp_path):
    path,payload,matrix = experiment(tmp_path)
    before = {p:hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.iterdir()}
    analyze(dialog,desktop_application,path)
    result = dialog._report['result']
    assert result['mapping_validation_passed'] and not result['can_apply'] and not result['hardware_validated']
    np.testing.assert_allclose(result['fitted_matrix'],matrix,atol=.002,rtol=0)
    assert 'hardware_validated=false' in dialog.resultText.toPlainText()
    assert len(result['validation'])==7
    out=tmp_path/'independent-report.json'
    assert dialog.save_report(out); complete(dialog,desktop_application)
    saved=json.loads(out.read_text())
    assert saved['input_sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
    assert saved['result']['mapping_validation_passed']
    assert before=={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in before}


def test_editing_invalidates_report_and_requires_saved_version_preserving_exact_decimals(dialog,desktop_application,tmp_path):
    path,_,_=experiment(tmp_path); analyze(dialog,desktop_application,path)
    dialog.recordedFields['z_um'].setText('21.720000000000000001')
    assert dialog._report is None and dialog._dirty and not dialog.saveReportButton.isEnabled()
    assert not dialog.start_analysis() and not dialog.save_report(tmp_path/'stale.json')
    new=tmp_path/'new-dir'/'edited.json'
    assert dialog.save_input(new); complete(dialog,desktop_application)
    saved=json.loads(new.read_text())
    assert saved['frames'][0]['recorded_position_um']['z_um']=='21.720000000000000001'
    assert saved['frames'][0]['target_position_um']['z_um']=='21.72'
    assert all(Path(row['path']).is_absolute() for row in saved['frames'])
    assert not dialog._dirty and dialog._input_path==new.resolve()


def test_only_training_pairs_allow_marks_and_saved_pixels_are_original_resolution(dialog,desktop_application,tmp_path):
    path,_,_=experiment(tmp_path); analyze(dialog,desktop_application,path)
    assert [dialog.pairCombo.itemText(i) for i in range(dialog.pairCombo.count())]==['O0-X','O1-Y']
    dialog.tabs.setCurrentIndex(1)
    assert dialog.load_training_pair(); complete(dialog,desktop_application)
    assert dialog.views[0]._image.size().width()==128
    point=(63.125,72.625); view=dialog.views[0]
    target=view.widget_point(point)
    event=QMouseEvent(QEvent.Type.MouseButtonPress,target,view.mapToGlobal(target.toPoint()),
                      Qt.MouseButton.LeftButton,Qt.MouseButton.LeftButton,Qt.KeyboardModifier.NoModifier)
    QCoreApplication.sendEvent(view,event)
    assert dialog._report is None and dialog._dirty
    np.testing.assert_allclose(dialog._payload['training_marks']['O0-X']['a_xy_px'],point,atol=1e-9)
    output=tmp_path/'marked.json'
    assert dialog.save_input(output); complete(dialog,desktop_application)
    data=json.loads(output.read_text())
    assert set(data['training_marks'])=={'O0-X','O1-Y'}
    np.testing.assert_allclose(data['training_marks']['O0-X']['a_xy_px'],point,atol=1e-9)


def test_new_source_clears_old_observation_identity_and_affected_marks(dialog,desktop_application,tmp_path):
    path,payload,_=experiment(tmp_path); load(dialog,desktop_application,path)
    assert dialog.select_source('O0',tmp_path/payload['frames'][1]['path']); complete(dialog,desktop_application)
    row=dialog._payload['frames'][0]
    assert row['sha256']==payload['frames'][1]['sha256']
    assert row['capture_id']==row['acquisition_identity']==row['position_evidence']==''
    assert set(row['recorded_position_um'].values())=={''} and row['target_position_um'] is None
    assert dialog._payload['training_marks']['O0-X']=={'a_xy_px':[],'b_xy_px':[]}
    assert dialog._payload['training_marks']['O1-Y']==payload['training_marks']['O1-Y']


@pytest.mark.parametrize('damage',['source','input'])
def test_publish_rechecks_final_sources_and_never_overwrites_existing_report(dialog,desktop_application,tmp_path,damage):
    path,payload,_=experiment(tmp_path); analyze(dialog,desktop_application,path)
    target=tmp_path/payload['frames'][0]['path'] if damage=='source' else path
    target.write_bytes(target.read_bytes()+b'changed')
    out=tmp_path/'rejected.json'
    assert dialog.save_report(out); complete(dialog,desktop_application)
    assert not out.exists() and '发布前' in dialog.statusLabel.text()
    existing=tmp_path/'retained.json'; existing.write_text('user file')
    assert dialog.save_report(existing); complete(dialog,desktop_application)
    assert existing.read_text()=='user file'


def test_input_save_never_overwrites_existing_file(dialog,desktop_application,tmp_path):
    path,_,_=experiment(tmp_path); load(dialog,desktop_application,path)
    before=path.read_bytes(); dialog.coordinateFrame.setText('changed coordinate description')
    assert dialog.save_input(path); complete(dialog,desktop_application)
    assert path.read_bytes()==before and dialog._dirty
    assert '已存在' in dialog.statusLabel.text()


def test_relative_source_paths_survive_relocation_and_rebase_across_directories(dialog,desktop_application,tmp_path):
    import shutil
    original=tmp_path/'experiment'; original.mkdir()
    path,_,_=experiment(original); load(dialog,desktop_application,path)
    saved=original/'portable.json'
    assert dialog.save_input(saved); complete(dialog,desktop_application)
    data=json.loads(saved.read_text())
    assert all(not Path(row['path']).is_absolute() for row in data['frames'])
    moved=tmp_path/'moved'; shutil.copytree(original,moved)
    shutil.rmtree(original)
    load(dialog,desktop_application,moved/'portable.json')
    assert dialog.start_analysis(); complete(dialog,desktop_application)
    assert dialog._report['result']['mapping_validation_passed'],dialog.statusLabel.text()
    # Saving above the experiment preserves portable child-directory references.
    parent_catalog=tmp_path/'parent.json'
    assert dialog.save_input(parent_catalog); complete(dialog,desktop_application)
    above=json.loads(parent_catalog.read_text())
    assert all(row['path'].startswith('moved/') for row in above['frames'])
    outside=tmp_path/'elsewhere'/'out.json'
    assert dialog.save_input(outside); complete(dialog,desktop_application)
    external=json.loads(outside.read_text())
    assert all(Path(row['path']).is_absolute() and Path(row['path']).parent==moved for row in external['frames'])
    assert dialog.start_analysis(); complete(dialog,desktop_application)
    assert dialog._report['result']['mapping_validation_passed'],dialog.statusLabel.text()


def test_analyze_uses_confirmed_saved_input_hash_and_clears_old_success(dialog,desktop_application,tmp_path):
    path,payload,_=experiment(tmp_path); analyze(dialog,desktop_application,path)
    payload['coordinate_frame']='changed after being loaded'
    path.write_text(json.dumps(payload),encoding='utf-8')
    assert dialog.start_analysis()
    assert dialog._report is None and '此前结果已作废' in dialog.resultText.toPlainText()
    complete(dialog,desktop_application)
    assert dialog._report is None and '不同于确认' in dialog.statusLabel.text()
    assert '映射检查通过' not in dialog.resultText.toPlainText()


@pytest.mark.parametrize('method',['accept','reject','close'])
def test_active_worker_blocks_modal_exit_until_native_thread_cleanup(dialog,desktop_application,tmp_path,monkeypatch,method):
    path,_,_=experiment(tmp_path); load(dialog,desktop_application,path)
    entered=Event(); release=Event(); finished=[]
    def held(*args,**kwargs):
        entered.set()
        while not release.wait(.01):
            pass
        if kwargs['cancelled'](): raise InterruptedError('cancelled')
        raise AssertionError('expected cancellation')
    monkeypatch.setattr(ui,'analyze_mapping_input',held)
    dialog.finished.connect(finished.append)
    assert dialog.start_analysis(); wait_for(desktop_application,entered.is_set)
    try:
        assert not dialog.load_input(path)
        getattr(dialog,method)(); desktop_application.processEvents()
        assert dialog.is_running() and not finished and dialog.isVisible()
        assert dialog._worker.cancelled.is_set()
    finally:
        release.set()
    complete(dialog,desktop_application)
    assert finished and not dialog.isVisible() and dialog._thread is None


def test_cancel_keeps_dialog_open_and_can_start_again_after_cleanup(dialog,desktop_application,tmp_path,monkeypatch):
    path,_,_=experiment(tmp_path); load(dialog,desktop_application,path)
    original=ui.analyze_mapping_input; entered=Event()
    def cooperative(*args,**kwargs):
        entered.set()
        while not kwargs['cancelled'](): time.sleep(.002)
        raise InterruptedError('cancelled')
    monkeypatch.setattr(ui,'analyze_mapping_input',cooperative)
    assert dialog.start_analysis(); wait_for(desktop_application,entered.is_set)
    dialog.request_cancel(); complete(dialog,desktop_application)
    assert dialog.isVisible() and dialog._report is None and not dialog._closing
    monkeypatch.setattr(ui,'analyze_mapping_input',original)
    assert dialog.start_analysis(); complete(dialog,desktop_application)
    assert dialog._report['result']['mapping_validation_passed']


def test_programmatic_edits_during_background_analysis_discard_late_result(dialog,desktop_application,tmp_path,monkeypatch):
    path,_,_=experiment(tmp_path); analyze(dialog,desktop_application,path)
    report=deepcopy(dialog._report); entered=Event(); release=Event()
    def held(*args,**kwargs):
        entered.set(); release.wait(5); return report
    monkeypatch.setattr(ui,'analyze_mapping_input',held)
    assert dialog.start_analysis(); wait_for(desktop_application,entered.is_set)
    dialog.coordinateFrame.setText('new edit while worker pending')
    release.set(); complete(dialog,desktop_application)
    assert dialog._report is None and dialog._dirty
    assert '输入已变更' in dialog.statusLabel.text()


def test_loaded_unknown_marks_and_nonfinite_values_are_not_silently_discarded(dialog,desktop_application,tmp_path):
    path,payload,_=experiment(tmp_path)
    payload['training_marks']['O2-H']=payload['training_marks']['O0-X']
    path.write_text(json.dumps(payload),encoding='utf-8')
    assert dialog.load_input(path); complete(dialog,desktop_application)
    assert dialog._input_path is None and '训练标点' in dialog.statusLabel.text()
    path.write_text('{"schema":"fdm.dsx.mapping-input/1","bad":NaN}',encoding='utf-8')
    assert dialog.load_input(path); complete(dialog,desktop_application)
    assert '非有限' in dialog.statusLabel.text()


def test_initial_geometry_clamped_and_all_actions_available_at_small_logical_size(dialog,desktop_application):
    available=dialog.screen().availableGeometry()
    assert dialog.height() <= available.height()-40
    dialog.resize(760,540); desktop_application.processEvents()
    for button in (dialog.analyzeButton,dialog.saveReportButton,dialog.cancelButton,dialog.closeButton):
        assert dialog.rect().contains(button.mapTo(dialog,button.rect().center()))
    scroll=dialog.tabs.widget(0)
    assert scroll.verticalScrollBar().maximum()>0
    scroll.verticalScrollBar().setValue(scroll.verticalScrollBar().maximum())
    desktop_application.processEvents()
    assert dialog.readyCheck.isVisible()
