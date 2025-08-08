import cv2
import numpy as np
from tqdm import tqdm

from .fixatons_metrics import multiMatch_metric, scanMatch_metric

shape = (320, 512)


def discretize(gt):
    import warnings

    warnings.warn("can improve the way GT is discretized")
    return gt / 255


def generate_sal_map(action_map):
    # generate saliency maps by Gaussian Blurring
    saliency_map = cv2.GaussianBlur(action_map, [0, 0], 9, 9) * 255.0
    return saliency_map


def get_saliency_maps_predictions(scanpaths):
    sal_map_dict = {}

    for scanpath in tqdm(scanpaths):
        key = get_key(scanpath)
        if key not in sal_map_dict:
            sal_map_dict[key] = []

        action_map = np.zeros(shape)

        xs = scanpath["X"]
        ys = scanpath["Y"]

        for y, x in zip(ys, xs):
            action_map[int(y), int(x)] = 1.0

        sal_map_dict[key].append(generate_sal_map(action_map))

    return sal_map_dict


def get_key(scanpath):
    return "test-{}-{}-{}".format(
        scanpath["condition"], scanpath["task"], scanpath["name"][:-4]
    )


def parse_key(key):
    key = key.split("-")
    return key[1], key[2], key[3] + ".jpg"


def get_GT_action_maps(gt):
    action_dict = {}

    for key, scanpaths in tqdm(gt.items()):
        if key not in action_dict:
            action_dict[key] = []

        for scanpath in scanpaths:
            action_map = np.zeros(shape)
            xs = scanpath["X"]
            ys = scanpath["Y"]
            for y, x in zip(ys, xs):
                action_map[int(y), int(x)] = 1.0

            action_dict[key].append(action_map)

    return action_dict


def get_GT_sal_maps(action_dict):
    sal_dict = {}

    for img_id in action_dict.keys():
        if img_id not in sal_dict:
            sal_dict[img_id] = []

        for action_map in action_dict[img_id]:
            sal_dict[img_id].append(generate_sal_map(action_map))

    return sal_dict


def get_nss_scores(predicted_sal_maps, gt_action_maps):
    nss_scores = []

    for img_id in tqdm(gt_action_maps.keys()):
        predicted_maps = predicted_sal_maps[img_id]
        gt_maps = gt_action_maps[img_id]

        for gt_map in gt_maps:
            for prediction_map in predicted_maps:
                score = nss(prediction_map, gt_map)
                if score is not None:
                    nss_scores.append(score)

    return {"NSS": np.mean(nss_scores)}


def nss(s_map, gt, eps=1e-5):
    if np.max(gt) == 255:
        gt = discretize(gt)

    xy = np.where(gt == 1)
    s_map_norm = (s_map - np.mean(s_map)) / (np.std(s_map) + eps)

    if np.sum(gt) == 0:
        return None
    return np.mean(s_map_norm[xy])


def get_ig_scores(predicted_sal_maps, gt, gt_sal_maps):
    ig = []

    for img_id in tqdm(gt_sal_maps.keys()):
        predicted_maps = predicted_sal_maps[img_id]
        gt_maps = gt_sal_maps[img_id]

        for gt_index, gt_map in enumerate(gt_maps):
            for prediction_map in predicted_maps:
                score = information_gain(prediction_map, gt[img_id][gt_index], gt_map)
                ig.append(score)

    return {"IG": np.mean(ig)}


def information_gain(
    predicted_sal_map: np.ndarray,
    gt_fixs: dict,
    gt_sal_map: np.ndarray,
    eps=1e-5,
) -> float:
    def normalize_map(sal_map):
        sal_map = np.array(sal_map, dtype=np.float32)
        if np.sum(sal_map) > 0:
            sal_map = sal_map / np.sum(sal_map)
        return sal_map

    predicted_sal_map_normalized = normalize_map(predicted_sal_map)
    gt_sal_map_normalized = normalize_map(gt_sal_map)

    x_coords = np.array(gt_fixs["X"], dtype=int)
    y_coords = np.array(gt_fixs["Y"], dtype=int)

    valid_mask = (
        (x_coords >= 0)
        & (x_coords < predicted_sal_map_normalized.shape[1])
        & (y_coords >= 0)
        & (y_coords < predicted_sal_map_normalized.shape[0])
    )

    x_coords = x_coords[valid_mask]
    y_coords = y_coords[valid_mask]

    if len(x_coords) == 0:
        return 0.0

    pred_probs = predicted_sal_map_normalized[y_coords, x_coords]
    gt_probs = gt_sal_map_normalized[y_coords, x_coords]

    pred_probs = np.clip(np.array(pred_probs), eps, 1.0)
    gt_probs = np.clip(np.array(gt_probs), eps, 1.0)

    return np.mean(np.log2(pred_probs / gt_probs))


def format_gt(gt):
    formatted_gt = {}
    for _, scanpath in gt.iterrows():
        img_id = get_key(scanpath)
        if img_id not in formatted_gt:
            formatted_gt[img_id] = []

        scanpath["start"] = (
            (np.cumsum([0] + scanpath["T"][:-1]) / 1000)
            if len(scanpath["T"]) > 1
            else np.array([0])
        )
        scanpath["end"] = np.cumsum(scanpath["T"]) / 1000

        formatted_gt[img_id].append(scanpath)

    return formatted_gt


def format_predictions(predictions):
    formatted_predictions = {}
    for scanpath in predictions:
        img_id = get_key(scanpath)
        if img_id not in formatted_predictions:
            formatted_predictions[img_id] = []

        scanpath["start"] = (
            (np.cumsum([0] + scanpath["T"][:-1]) / 1000)
            if len(scanpath["T"]) > 1
            else np.array([0])
        )
        scanpath["end"] = np.cumsum(scanpath["T"]) / 1000

        formatted_predictions[img_id].append(scanpath)

    return formatted_predictions


def get_fixatons_scores(data1, data2, same=False):
    scanmatches = list()
    multimatches = list()

    def format_scanpath(scanpath):
        return np.array(
            [
                np.asarray(scanpath["X"]).flatten(),
                np.asarray(scanpath["Y"]).flatten(),
                np.asarray(scanpath["start"]).flatten(),
                np.asarray(scanpath["end"]).flatten(),
            ]
        ).T

    for img_id in tqdm(data1.keys()):
        scanpaths1 = data1[img_id]
        scanpaths2 = data2[img_id]

        img_scanmathes = list()
        img_multimatches = list()

        for i, scanpath1 in enumerate(scanpaths1):
            scanpath1_np = format_scanpath(scanpath1)

            if same:
                other = scanpaths2[i + 1 :]
            else:
                other = scanpaths2

            for scanpath2 in other:
                scanpath2_np = format_scanpath(scanpath2)

                scanmath = scanMatch_metric(
                    scanpath1_np, scanpath2_np, shape[1], shape[0]
                )
                if scanmath is not None and not np.isnan(scanmath).any():
                    img_scanmathes.append(scanmath)

                multimatch = multiMatch_metric(
                    scanpath1_np, scanpath2_np, shape[1], shape[0]
                )
                if not np.isnan(multimatch).any():
                    img_multimatches.append(multimatch)

        scanmatches.append(np.mean(img_scanmathes))
        multimatches.append(np.mean(img_multimatches, axis=0))

    return np.mean(scanmatches), np.mean(multimatches, axis=0)


def get_metrics(gt, predictions):
    gt = format_gt(gt)
    formatted_predictions = format_predictions(predictions)

    scanmath_gt, multimatch_gt = get_fixatons_scores(gt, gt, same=True)
    scanmath_pred, multimatch_pred = get_fixatons_scores(formatted_predictions, gt)

    pred_sal_dict = get_saliency_maps_predictions(predictions)
    gt_action_dict = get_GT_action_maps(gt)
    gt_sal_dict = get_GT_sal_maps(gt_action_dict)

    ig_dict = get_ig_scores(pred_sal_dict, gt, gt_sal_dict)
    nss_dict = get_nss_scores(pred_sal_dict, gt_action_dict)

    return {
        **nss_dict,
        **ig_dict,
        "scanMatch_gt": scanmath_gt,
        "multiMatch_gt": multimatch_gt,
        "scanMatch_pred": scanmath_pred,
        "multiMatch_pred": multimatch_pred,
    }
