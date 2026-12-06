import json
from pathlib import Path
import sys

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from audit_dataset import audit_dataset, source_key


def test_source_key():
    assert source_key('IMG_0692_JPG_jpg.rf.abc.jpg') == source_key('IMG_0692_JPG_jpg.rf.def.jpg')
    assert source_key('new_IMG_0692.jpg') != source_key('IMG_0692.jpg')


def test_audit(tmp_path):
    for split, suffix, color in [('train', 'a', (100, 100, 100)), ('valid', 'b', (50, 80, 120)), ('test', 'c', (100, 100, 100))]:
        folder = tmp_path / split
        folder.mkdir()
        name = f'IMG_1.rf.{suffix}.png'
        Image.new('RGB', (20, 20), color).save(folder / name)
        data = {
            'images': [{'id': 0, 'file_name': name, 'width': 20, 'height': 20}],
            'categories': [{'id': 1, 'name': 'Corner'}],
            'annotations': [{'image_id': 0, 'category_id': 1, 'bbox': [18, 18, 2.2, 2]}],
        }
        (folder / '_annotations.coco.json').write_text(json.dumps(data), encoding='utf-8')
    report = audit_dataset(tmp_path, check_images=True)
    assert report['total_images'] == 3
    assert report['class_counts']['Corner'] == 3
    assert len(report['cross_split_source_names']) == 1
    assert report['splits']['train']['out_of_bounds_boxes'] == 1
    assert report['splits']['train']['image_checks']['near_grayscale'] == 1
    assert report['splits']['valid']['image_checks']['near_grayscale'] == 0
    assert report['splits']['test']['image_checks']['checked'] == 1
