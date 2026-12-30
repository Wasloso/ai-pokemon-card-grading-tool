"""Resolve historical flat imports and python -m commands without loading ML at startup."""
import importlib
import importlib.util
import sys

GROUPS = {'card_grader.vision': 'border_measurement capture_quality card_boundary card_layout centering edge_quality front_guidance geometry images inner_guidance regions',
          'card_grader.damage': 'damage_metrics damage_regions damage_severity edge_regions edge_whitening whitening',
          'card_grader.grading': 'grading_engine grading_standards severity_config',
          'card_grader.manual': 'manual_centering manual_damage manual_geometry',
          'card_grader.ml': 'features wear_inference',
          'card_grader_tools.calibration': 'bgs_validation calibration_dataset centering_calibration edge_calibration',
          'card_grader_tools.review': 'front_review damage_review',
          'card_grader_tools.audit': 'measurement_validation wear_audit wear_transfer wear_triage whitening_audit',
          'card_grader_tools.training': 'wear_classifier'}
_TARGETS = {"card_grader." + name: group + "." + name
            for group, names in GROUPS.items() for name in names.split()}


class _Legacy:
    # Registered after the normal Python finders. Never handle other packages.
    @classmethod
    def find_spec(cls, fullname, path=None, target=None):
        if fullname in _TARGETS:
            return importlib.util.spec_from_loader(fullname, cls())

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        name = module.__name__
        sys.modules[name] = importlib.import_module(_TARGETS[name])

    def get_code(self, fullname):
        # runpy uses get_code, bypassing exec_module for a -m invocation.
        target = _TARGETS[fullname]
        return compile(f"import runpy\nrunpy.run_module({target!r}, run_name='__main__', alter_sys=True)",
                       f"<{fullname}>", "exec")


def install():
    if _Legacy not in sys.meta_path:
        sys.meta_path.append(_Legacy)
