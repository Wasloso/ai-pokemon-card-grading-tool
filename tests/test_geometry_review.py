import json

from PIL import Image

from card_grader.cli import main


def test_manual_geometry_and_preview(tmp_path):
    source = tmp_path / 'source.png'
    output = tmp_path / 'result'
    Image.new('RGB', (400, 400), 'white').save(source)
    assert main([str(source), '--output', str(output), '--corners',
                 '80', '50', '250', '75', '270', '320', '60', '300']) == 0
    report = json.loads((output / 'report.json').read_text())
    assert report['geometry_source'] == 'manual'
    assert report['geometry_status'] == 'needs_review'
    assert Image.open(output / 'rectified.png').size == (630, 880)
    assert Image.open(output / 'rectified_preview.png').size == (678, 928)


def test_manual_rotation(tmp_path):
    source = tmp_path / 'source.png'
    output = tmp_path / 'result'
    Image.new('RGB', (400, 400), 'white').save(source)
    assert main([str(source), '--output', str(output), '--corners',
                 '80', '50', '250', '75', '270', '320', '60', '300', '--rotate-180']) == 0
    report = json.loads((output / 'report.json').read_text())
    assert report['corners'][0] == [270.0, 320.0]
    assert report['rotation_180'] is True
