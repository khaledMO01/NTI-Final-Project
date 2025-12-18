import numpy as np

def compute_body_language_metrics(results):
    gesture_frames = 0
    total_frames = 0
    posture_values = []
    nose_positions = []

    for r in results:
        if r.keypoints is None or r.keypoints.xy.shape[0] == 0:
            continue

        kpts = r.keypoints.xy[0].cpu().numpy()

        nose = kpts[0]
        left_shoulder, right_shoulder = kpts[5], kpts[6]
        left_hip, right_hip = kpts[11], kpts[12]
        left_elbow, left_wrist = kpts[7], kpts[9]
        right_elbow, right_wrist = kpts[8], kpts[10]

        if (left_wrist[1] < left_elbow[1]) or (right_wrist[1] < right_elbow[1]):
            gesture_frames += 1

        shoulder_y = (left_shoulder[1] + right_shoulder[1]) / 2
        hip_y = (left_hip[1] + right_hip[1]) / 2
        posture_values.append(hip_y - shoulder_y)

        nose_positions.append(nose)
        total_frames += 1

    return {
        "gesture_rate": gesture_frames / max(total_frames, 1),
        "posture_stability": float(np.std(posture_values)),
        "head_movement": float(np.std(nose_positions, axis=0).mean())
    }
