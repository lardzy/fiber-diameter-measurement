"""Small TIFF fixtures model DSX's separate ImageDescription and EXIF IFD XML."""
from __future__ import annotations

import json
import struct
from xml.sax.saxutils import escape

import numpy as np
import pytest
import tifffile

from fdm.services.device_image_io import inspect_source, read_channel
from fdm.services.raster_io import raster_plane_to_numpy


def description(*, correction="", scale="500000", image_data="Color"):
    return f'''<TiffTagDescData><emImageData>{image_data}</emImageData>{correction}
    <ColorImageData><ColorDataPerPixelX>{scale}</ColorDataPerPixelX>
    <ColorDataPerPixelY>2000000</ColorDataPerPixelY><ColorDataPerPixelZ>1</ColorDataPerPixelZ></ColorImageData>
    <HeightImageData><HeightDataPerPixelX>500000</HeightDataPerPixelX>
    <HeightDataPerPixelY>2000000</HeightDataPerPixelY><HeightDataPerPixelZ>10000</HeightDataPerPixelZ></HeightImageData>
    <AE>true</AE><AETargetValue>163</AETargetValue></TiffTagDescData>'''


def common(x="1000000", y="1000000", z="1000000"):
    return ''.join(f'<ImageCommonCalibrationValue{a}>{escape(v)}</ImageCommonCalibrationValue{a}>'
                   for a, v in zip('XYZ', (x, y, z)))


def maker(*, x="1000000", kind="ColorExtendHeight", extra=""):
    return f'''<ExifTagDescData>{common(x)}
    <AcquistionCommonSettingInfo><ImageType>{kind}</ImageType><Zposition>-26354.61</Zposition></AcquistionCommonSettingInfo>
    <ExtendSettingInfo><ExtendMode>Fine</ExtendMode><ZSliceTotal>19</ZSliceTotal><ZSliceCount>0</ZSliceCount>
    <ZStartPosition>-26593.53</ZStartPosition><ZEndPosition>-26180.850000000002</ZEndPosition>
    <ZPitchTravel>21.72</ZPitchTravel><ExtendBlurCorrection>true</ExtendBlurCorrection></ExtendSettingInfo>
    <StagePositionInfo><StagePositionX>-1875</StagePositionX><StagePositionY>-1875</StagePositionY></StagePositionInfo>
    {extra}</ExifTagDescData>'''


def write_dsx(path, *, desc=None, maker_xml=None, height=True, extra_pages=()):
    rgb = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    zmap = np.array([[0, 1, 300], [1000, 60000, 65535]], dtype=np.uint16)
    page_defs = [(rgb, description() if desc is None else desc, maker_xml)]
    page_defs += [(np.zeros((1, 1, 3), np.uint8), 'THUMBNAIL', None)]
    if height:
        page_defs.append((zmap, 'HEIGHT', None))
    page_defs += [(np.zeros((1, 2, 3), np.uint8), 'MAPIMAGE', None), *extra_pages]
    with tifffile.TiffWriter(path, byteorder='<') as writer:
        for array, text, note in page_defs:
            writer.write(array, description=text, photometric='rgb' if array.ndim == 3 else 'minisblack',
                         metadata=None, extratags=[(65000, 'I', 1, 0, False)] if note is not None else [])
    # tifffile intentionally does not write ExifTag. Convert our reserved tag
    # into a real EXIF pointer and append a minimal EXIF IFD containing MakerNote.
    data = bytearray(path.read_bytes())
    with tifffile.TiffFile(path) as tiff:
        slots = [(p.tags[65000].offset, page_defs[i][2]) for i, p in enumerate(tiff.pages)
                 if 65000 in p.tags]
    for slot, note in slots:
        payload = note.encode('utf-8') if isinstance(note, str) else note
        if len(data) % 2:
            data.append(0)
        exif_offset = len(data)
        payload_offset = exif_offset + 2 + 12 + 4
        data.extend(struct.pack('<HHHI', 1, 37500, 7, len(payload)))
        data.extend(struct.pack('<II', payload_offset, 0))
        data.extend(payload)
        struct.pack_into('<HHII', data, slot, 34665, 4, 1, exif_offset)
    path.write_bytes(data)
    return rgb, zmap


def test_default_makernote_keeps_pixels_scales_and_provenance(tmp_path):
    path = tmp_path / '真实结构.dsx'
    rgb, zmap = write_dsx(path, maker_xml=maker())
    channels = inspect_source(path)
    assert [c.kind for c in channels] == ['color', 'height']
    for c, expected in zip(channels, [rgb, zmap]):
        np.testing.assert_array_equal(raster_plane_to_numpy(read_channel(c)), expected)
        assert c.calibration.pixel_size_x == .5
        assert c.calibration.pixel_size_y == 2
        ev = c.calibration_evidence
        assert ev['common_calibration'] == dict.fromkeys('xyz', '1000000')
        assert ev['common_calibration_status'] == 'default'
        assert ev['common_calibration_sources']['x'] == [{
            'source': 'Exif.MakerNote', 'page_index': 0,
            'xml_path': '/ExifTagDescData/ImageCommonCalibrationValueX', 'value': '1000000'}]
        assert ev['pixel_size_sources']['x'][0]['source'] == 'ImageDescription'
        assert not c.calibration_issue
    assert channels[1].calibration_evidence['pixel_size_um']['z'] == .01
    md = channels[0].source_metadata()['dsx_metadata']
    assert md['image_type'] == 'ColorExtendHeight'
    assert md['page_role'] == 'extended_focus_color'
    assert channels[1].dsx_metadata['page_role'] == 'height_map'
    assert [p['role'] for p in md['pages']] == ['color_image', 'thumbnail_preview', 'height_map', 'map_preview']
    assert md['raw_z_stack_verified'] is False
    assert md['acquisition_parameters']['ExtendSettingInfo/ZEndPosition'] == '-26180.850000000002'
    assert md['acquisition_parameters']['ExtendSettingInfo/ZSliceTotal'] == '19'
    assert md['stage_position']['StagePositionX'] == '-1875'
    assert json.loads(json.dumps(md, ensure_ascii=False)) == md
    md['stage_position']['StagePositionX'] = 'changed'
    assert channels[0].dsx_metadata['stage_position']['StagePositionX'] == '-1875'


@pytest.mark.parametrize('value', ['2000000', '1000000.00000000001', '0', '-1', 'nan', 'invalid', ''])
def test_nondefault_or_invalid_makernote_never_guesses_correction(tmp_path, value):
    path = tmp_path / 'correction.dsx'
    rgb, _ = write_dsx(path, maker_xml=maker(x=value))
    channel = inspect_source(path)[0]
    assert channel.calibration is None
    assert channel.calibration_issue
    assert channel.calibration_evidence['common_calibration']['x'] == value
    assert channel.calibration_evidence['pixel_size_um']['x'] == .5
    np.testing.assert_array_equal(raster_plane_to_numpy(read_channel(channel)), rgb)


def test_equal_numeric_sources_are_retained_and_conflict_is_explicit(tmp_path):
    path = tmp_path / 'sources.dsx'
    write_dsx(path, desc=description(correction=common('1e6')), maker_xml=maker())
    channel = inspect_source(path)[0]
    assert channel.calibration is not None
    assert [s['source'] for s in channel.calibration_evidence['common_calibration_sources']['x']] == ['ImageDescription', 'Exif.MakerNote']
    write_dsx(path, desc=description(correction=common()), maker_xml=maker(x='2000000'))
    channel = inspect_source(path)[0]
    assert channel.calibration is None
    assert '来源冲突' in channel.calibration_issue
    assert channel.calibration_evidence['common_calibration']['x'] is None
    assert [s['value'] for s in channel.calibration_evidence['common_calibration_sources']['x']] == ['1000000', '2000000']


def test_missing_makernote_preserves_legacy_import_without_claiming_verified_default(tmp_path):
    path = tmp_path / 'legacy.dsx'
    write_dsx(path)
    channel = inspect_source(path)[0]
    assert channel.calibration.pixel_size_x == .5
    assert channel.calibration_evidence['common_calibration_status'] == 'missing_or_partial'
    assert channel.calibration_evidence['common_calibration'] == dict.fromkeys('xyz')


@pytest.mark.parametrize('bad_xml', ['<ExifTagDescData><broken>', '<Other>unexpected</Other>', b'\xff\xfeinvalid'])
def test_malformed_makernote_does_not_silently_enable_calibration(tmp_path, bad_xml):
    path = tmp_path / 'broken.dsx'
    rgb, _ = write_dsx(path, maker_xml=bad_xml)
    channel = inspect_source(path)[0]
    assert channel.calibration is None
    assert '无法解析' in channel.calibration_issue
    assert channel.dsx_metadata['xml_sources'][1]['status'] == 'invalid_xml'
    np.testing.assert_array_equal(raster_plane_to_numpy(read_channel(channel)), rgb)


def test_malformed_primary_xml_is_clear_error(tmp_path):
    path = tmp_path / 'broken.dsx'
    write_dsx(path, desc='<TiffTagDescData><broken>', maker_xml=maker())
    with pytest.raises(ValueError, match='ImageDescription XML'):
        inspect_source(path)


def test_utf16_makernote_and_inactive_extend_settings_do_not_imply_stack(tmp_path):
    path = tmp_path / 'snapshot.dsx'
    note = ('<?xml version="1.0" encoding="utf-16"?>' + maker(kind='ColorSnap')).encode('utf-16')
    write_dsx(path, maker_xml=note, height=False)
    channels = inspect_source(path)
    assert len(channels) == 1
    assert channels[0].calibration is not None
    md = channels[0].dsx_metadata
    assert md['page_role'] == 'color_snapshot'
    assert md['acquisition_parameters']['ExtendSettingInfo/ExtendBlurCorrection'] == 'true'
    assert md['raw_z_stack_verified'] is False


def test_multi_ifd_uses_page_local_scale_and_preserves_local_conflict(tmp_path):
    path = tmp_path / 'multiple.dsx'
    second = np.full((2, 3, 3), 42, np.uint8)
    write_dsx(path, maker_xml=maker(kind='ColorSnap'), height=False,
              extra_pages=[(second, description(scale='700000'), maker(x='2000000', kind='ColorSnap'))])
    channels = inspect_source(path)
    assert len(channels) == 2
    assert channels[0].calibration.pixel_size_x == .5
    assert channels[1].calibration is None
    assert '来源冲突' in channels[1].calibration_issue
    assert channels[1].calibration_evidence['pixel_size_um']['x'] == .7
    assert channels[1].calibration_evidence['pixel_size_sources']['x'][0]['page_index'] == 3
    np.testing.assert_array_equal(raster_plane_to_numpy(read_channel(channels[1])), second)
    assert channels[1].dsx_metadata['raw_z_stack_verified'] is False


def test_repeated_conflicting_xml_values_are_not_overwritten(tmp_path):
    path = tmp_path / 'duplicate.dsx'
    write_dsx(path, maker_xml=maker(extra='<ImageCommonCalibrationValueX>2000000</ImageCommonCalibrationValueX>'))
    channel = inspect_source(path)[0]
    assert channel.calibration is None
    assert len(channel.calibration_evidence['common_calibration_sources']['x']) == 2
