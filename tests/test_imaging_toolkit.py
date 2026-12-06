from PIL import Image, ImageDraw

from medvlm.tools.imaging import ImagingToolkit


def _phantom() -> Image.Image:
    image = Image.new("L", (256, 256), 40)
    draw = ImageDraw.Draw(image)
    draw.ellipse((24, 24, 232, 232), fill=120)
    draw.ellipse((112, 112, 144, 144), fill=240)
    return image


def test_quality_returns_named_result_and_metrics() -> None:
    result = ImagingToolkit().quality(_phantom())
    assert result.name == "quality"
    assert result.ok is True
    assert result.as_dict()["source"] == "imaging.quality"
    assert "metrics" in result.data
    assert "action" in result.data


def test_measure_grid_returns_nine_rois_and_grounding() -> None:
    data = ImagingToolkit().measure_grid(_phantom()).as_dict()
    assert data["grid"] == 3
    assert len(data["rois"]) == 9
    assert data["grounded"]["high_density"] is True
    assert any(roi["max_hu"] >= 60 for roi in data["rois"])


def test_nodule_candidates_are_bounded_and_explicitly_not_diagnostic() -> None:
    data = ImagingToolkit().nodule_candidates(_phantom(), min_area=4).as_dict()
    assert data["count"] >= 1
    assert data["count"] <= 8
    assert len(data["candidates"]) == data["count"]
    assert "不是结节诊断" in data["note"]


def test_hu_convert_summary_and_unknown_tool() -> None:
    toolkit = ImagingToolkit()
    summary = toolkit.hu_convert(_phantom()).as_dict()
    assert summary["max_hu"] > summary["mean_hu"]
    one = toolkit.hu_convert(_phantom(), pixel=0).as_dict()
    assert "hu" in one
    unknown = toolkit.run("no_such_tool", _phantom()).as_dict()
    assert unknown["ok"] is False
    assert "unknown" in unknown["error"]
