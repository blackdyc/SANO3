"""MMSeg-compatible intersection/union and dataset-level segmentation metrics."""
import numpy as np
import torch


def intersection_and_union(prediction, label, num_classes, ignore_index=255):
    # Adapted from OpenMMLab MMSegmentation IoUMetric (Apache-2.0).
    label = torch.as_tensor(label, device=prediction.device)
    if label.shape != prediction.shape:
        raise ValueError(f'Prediction and label sizes differ: {prediction.shape} vs {label.shape}')
    valid = label != ignore_index
    prediction, label = prediction[valid], label[valid]
    intersection = prediction[prediction == label]
    inter = torch.histc(intersection.float(), bins=num_classes, min=0, max=num_classes - 1).cpu()
    pred = torch.histc(prediction.float(), bins=num_classes, min=0, max=num_classes - 1).cpu()
    gt = torch.histc(label.float(), bins=num_classes, min=0, max=num_classes - 1).cpu()
    return inter, pred + gt - inter, pred, gt


def summarize(rows):
    """Compute dataset metrics from accumulated pixel counts."""
    inter, union, pred, gt = (sum(values) for values in zip(*rows))
    if not gt.sum():
        raise ValueError('No labeled pixels in this evaluation. Check the label maps or image limit.')
    with np.errstate(divide='ignore', invalid='ignore'):
        values = dict(aAcc=(inter.sum() / gt.sum()).numpy(),
                      mIoU=(inter / union).numpy(), mAcc=(inter / gt).numpy(),
                      mDice=(2 * inter / (pred + gt)).numpy())
    metrics = {key: float(np.round(np.nanmean(value) * 100, 2)) for key, value in values.items()}
    stats = np.asarray([[x.numpy() for x in row] for row in rows])
    return metrics, values['mIoU'] * 100, stats
