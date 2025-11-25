import os
import torch
from ultralytics import RTDETR

if __name__ == "__main__":
    # ── 안정성 기본 셋업 ─────────────────────────────────────────────────────────
    # AMP로 인한 overflow 방지, TF32 허용으로 수치/성능 균형
    try:
        torch.use_deterministic_algorithms(False)
    except Exception:
        pass
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    # ── 모델 로드 ────────────────────────────────────────────────────────────────
    # rtdetr-l.pt 대신, 필요 시 rtdetr-x.pt 등 변경 가능
    model = RTDETR("C:/trash/runs/RT-DETRv3-l/weights/last.pt")

    # ── 학습 파라미터 (NaN 회피용 보수 설정) ─────────────────────────────────────
    model.train(
        data="C:/trash/data.yaml",
        epochs=100,
        imgsz=768,
        batch=8,                # 배치 다소 줄여서 안정성 확보
        workers=8,

        # 1) AMP 비활성화(가장 큰 효과)
        amp=False,

        # 2) Optim & LR 스케줄: 초반 LR 낮추고, 끝값은 너무 낮지 않게
        optimizer="AdamW",
        lr0=5e-5,              # 2e-4 → 5e-5로 하향
        lrf=0.1,               # 최종 LR 비율 상향(0.01→0.1)으로 과도 저하 방지
        weight_decay=0.01,
        warmup_epochs=10,      # 워밍업 5→10으로 확대
        cos_lr=False,          # cos 스케줄 비활성화(진폭 큰 변동 방지)
        patience=20,           # 조기종료 소폭 여유

        # 3) 증강 보수화: 과격 증강은 bbox 수치 불안정 초래 가능
        mosaic=0.2,            # 0.5 → 0.2
        close_mosaic=30,       # 후반부 모자이크 종료
        mixup=0.0,             # 혼합 금지
        degrees=0.0,
        translate=0.05,
        scale=0.1,
        shear=0.0,
        perspective=0.0,

        # 4) 기타
        device=0,              # GPU 지정
        cache=False,           # 캐시는 환경 따라 불안정할 수 있어 일단 off
        resume=False           # 문제 있는 체크포인트에서 재개 방지
    )