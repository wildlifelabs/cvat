import base64
import io
import json

import numpy as np
import yaml
from model_handler import ModelHandler, GIRAFFE_CLASS_ID
from PIL import Image


def init_context(context):
    context.logger.info("Init context...  0%")

    # Read the label spec from function.yaml so the tracked class id is driven by the
    # deployment configuration rather than a hard-coded constant.
    with open("/opt/nuclio/function.yaml", "rb") as function_file:
        functionconfig = yaml.safe_load(function_file)

    labels_spec = functionconfig["metadata"]["annotations"]["spec"]
    labels = {item["id"]: item["name"] for item in json.loads(labels_spec)}
    giraffe_id = next((lid for lid, name in labels.items() if name == "giraffe"), GIRAFFE_CLASS_ID)

    model = ModelHandler(giraffe_class_id=giraffe_id, context=context)
    context.user_data.model = model

    context.logger.info("Init context...100%")


def handler(context, event):
    context.logger.info("Run YOLOv8 + SORT giraffe tracker")
    data = event.body
    buf = io.BytesIO(base64.b64decode(data["image"]))
    shapes = data.get("shapes")
    states = data.get("states")
    context.logger.error("********START INPUT*********")
    context.logger.warn(str(len(data["image"])))
    context.logger.warn(str(shapes))
    context.logger.warn(str(states))
    context.logger.error("********END*********")
    # PIL decodes the payload as RGB, and YOLOv8 ONNX expects RGB input (matching the
    # yolov7 serverless example, which converts back to RGB before inference). Do NOT flip
    # to BGR here: feeding BGR would shift the color distribution and lower detection score.
    image = np.array(Image.open(buf).convert("RGB")).copy()

    # The tracker processes the whole frame at once: it seeds tracks from the provided
    # shapes on the initialising frame and associates detections against prior states
    # afterwards. A single call returns both the output shapes and their signed states.
    results = context.user_data.model.infer(image, shapes, states)
    context.logger.error("********START OUTPUT*********")
    context.logger.error(json.dumps(results))
    context.logger.error("********END*********")
    return context.Response(
        body=json.dumps(results), headers={}, content_type="application/json", status_code=200
    )
