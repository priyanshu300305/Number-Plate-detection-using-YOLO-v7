import sys
sys.path.insert(0, ".")
from anpr.ocr import clean_plate
from anpr.tracker import PlateTracker, iou


def test_clean_plate_fixes_confusions():
    assert clean_plate("JHO1AB1Z34") == ("JH01AB1234", True)
    assert clean_plate("jh 01 ab 1234") == ("JH01AB1234", True)
    assert clean_plate("MH12DE1433") == ("MH12DE1433", True)
    assert clean_plate("XYZ")[1] is False


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_tracker_keeps_identity_and_votes():
    tr = PlateTracker(max_age=2)
    m, _ = tr.update([(0, 0, 50, 20)], 0); t = m[0][0]
    t.add_read("JH01AB1234", 0.9, True); t.add_read("JH01A81234", 0.5, False)
    m, _ = tr.update([(2, 1, 52, 21)], 1)
    assert m[0][0].id == t.id and t.best == "JH01AB1234"
    _, expired = tr.update([], 5)
    assert expired and expired[0].id == t.id
