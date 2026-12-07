from io import BytesIO
import json

from fastapi.testclient import TestClient
from PIL import Image
from .main import create_app
from .predictor import select_predictions


class TestPredictor:
    __test__ = False
    kind = "test-only"
    class_names = {0: "A", 1: "B", 2: "other"}

    def predict(self, image, metadata):
        assert image.mode == "RGB"
        assert metadata["bodyParts"] == ["arm", "leg"]
        return {"predictions": [], "isUncertain": True, "model": self.kind, "metadataUsed": False}


def inputs(**changes):
    return dict({"symptoms": json.dumps(["itching"]), "bodyParts": json.dumps(["arm", "leg"]),
                 "textures": "[]", "duration": "ONE_DAY"}, **changes)


def pic():
    buffer = BytesIO()
    Image.new("RGB", (32, 32), "gray").save(buffer, format="PNG")
    return ("sample.png", buffer.getvalue(), "image/png")


def test_api():
    with TestClient(create_app(TestPredictor)) as c:
        assert c.get("/health").json()["model"] == "test-only"
        r = c.post("/predict", data=inputs(), files={"image": pic()})
        assert r.status_code == 200
        assert r.json()["metadataUsed"] is False
        for changes in [{"symptoms": "bad"}, {"bodyParts": "[]"},
                        {"symptoms": '["itching","no_relevant_experience"]'},
                        {"duration": "bad"}, {"textures": '["bad"]'}]:
            assert c.post("/predict", data=inputs(**changes), files={"image": pic()}).status_code == 422
        assert c.post("/predict", data=inputs(), files={"image": ("bad.png", b"bad", "image/png")}).status_code == 422
        assert c.post("/predict", data=inputs(), files={"image": ("bad.txt", b"x", "text/plain")}).status_code == 415
        assert c.post("/predict", data=inputs(), files={"image": ("big.png", b"x" * (10*1024*1024+1), "image/png")}).status_code == 413


def test_selection():
    assert select_predictions([.2, .6, .2], {0:"A",1:"B",2:"other"})[0] == [{"label":"B","score":.6},{"label":"A","score":.2}]
    assert select_predictions([.1,.2,.7], {0:"A",1:"B",2:"other"}) == ([], "other_top1")
    assert select_predictions([.1]*10, dict(enumerate("ABCDEFGHIJ"))) == ([], "below_threshold")
