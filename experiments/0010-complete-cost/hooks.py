"""The E8 distillation batch hook (spec 0009, AC-2). Reads no case.

distill_hook runs the frozen E1 teacher on the complete patch, then drops channels exactly as the
E3 dropout_hook does, from the same rng and with one call to _drop, so E8 sees the patches and the
drops of E3 at the same seed and only its label differs. The label becomes
(1 - alpha) * y + alpha * sigmoid(teacher logits). BCE is linear in its target, so the BCE half of
the unchanged Trainer.step loss is label loss plus distillation loss, and no loss code changes.
"""
import torch
from common.strategies import _drop


def soft_label(y, teacher_prob, alpha):
    """(1 - alpha) * y + alpha * teacher_prob; alpha = 0 gives back y itself."""
    if alpha == 0:
        return y
    return (1 - alpha) * y + alpha * teacher_prob


def teacher_prob(teacher, image):
    """sigmoid(teacher(image)) in eval mode, float32, with no autocast and no gradient."""
    teacher.eval()
    with torch.no_grad(), torch.autocast(device_type=image.device.type, enabled=False):
        return torch.sigmoid(teacher(image.float()).float())


def distill_hook(batch, rng, teacher, alpha):
    """The E8 batch hook: the teacher sees the complete image, the student the dropped one."""
    p = teacher_prob(teacher, batch["image"])
    image, _ = _drop(batch, rng)
    return {**batch, "image": image, "label": soft_label(batch["label"], p, alpha)}
