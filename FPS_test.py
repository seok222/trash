# final_benchmark_single_image_multiscale_trt_fixed.py
import time, csv, torch, gc, os, cv2, numpy as np
from ultralytics import YOLO, RTDETR

# ===================== 사용자 경로/옵션 =====================
DATA = r"C:/trash/data.yaml"
PROJECT = r"C:/trash/runs"
TEST_IMAGE = r"C:/trash/Training_10k/images/561196@0_07001_220822_P1_T3__0674.jpg"

MODELS = [
    ("yolo11n", "yolo",     r"C:/trash/runs/YOLOv11n_fine_tune/weights/11n_best.pt"),
    ("yolo11s", "yolo",     r"C:/trash/runs/YOLOv11s_fine_tune/weights/11s_best.pt"),
    ("rtdetrv3_l", "rtdetr", r"C:/trash/runs/RT-DETRv3-l/weights/RT_best.pt"),
]

IMGSZ_LIST = [640, 896, 1280]

CONF = 0.25
MAX_DET = 300
AUGMENT = False

WARMUP = 20
ITERS = 100
TRIM_RATIO = 0.2

# TensorRT export 옵션
TRT_FP16 = True
TRT_DYNAMIC = False           # 기본 False로 안정화
TRT_EXPORT_IMGSZ = 640        # 엔진 빌드 기본 크기

# ===========================================================

def ensure_dirs():
    os.makedirs(PROJECT, exist_ok=True)

def clean_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.synchronize()

def read_image(path):
    img = cv2.imread(path)
    if img is None:
        print(f"[WARN] Cannot load image: {path}. Using random image.")
        img = np.random.randint(0,255,(1080,1920,3),dtype=np.uint8)
    return img

def export_to_trt(kind: str, weight_pt: str) -> str:
    """
    .pt → .engine (이미 있으면 재사용)
    반환: .engine 경로
    """
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 환경이 필요합니다.")

    base_dir = os.path.dirname(weight_pt)
    stem = os.path.splitext(os.path.basename(weight_pt))[0]
    # 예상 파일명(참고용)
    expected = os.path.join(base_dir, f"{stem}.engine")

    if os.path.exists(expected):
        print(f"[TRT] 엔진 재사용: {expected}")
        return expected

    print(f"[TRT] 내보내기 시작: {weight_pt} (fp16={TRT_FP16}, dynamic={TRT_DYNAMIC}, imgsz={TRT_EXPORT_IMGSZ})")
    model = YOLO(weight_pt) if kind == "yolo" else RTDETR(weight_pt)

    # export의 반환값을 최우선으로 사용
    out = model.export(format="engine", imgsz=TRT_EXPORT_IMGSZ, half=TRT_FP16, dynamic=TRT_DYNAMIC)

    # out이 경로/리스트/None 등일 수 있어 처리
    engine_path = None
    if isinstance(out, str) and out.endswith(".engine"):
        engine_path = out
    elif isinstance(out, (list, tuple)):
        for x in out:
            if isinstance(x, str) and x.endswith(".engine"):
                engine_path = x
                break

    # 폴더에서 .engine 재검색
    if engine_path is None or not os.path.exists(engine_path):
        cands = [os.path.join(base_dir, f) for f in os.listdir(base_dir) if f.endswith(".engine")]
        if cands:
            # 최신 파일 우선
            cands.sort(key=lambda p: os.path.getmtime(p), reverse=True)
            engine_path = cands[0]

    if engine_path is None or not os.path.exists(engine_path):
        raise FileNotFoundError("TensorRT 엔진 파일을 찾지 못했습니다. (Ultralytics/TensorRT 설치 확인)")

    print(f"[TRT] 내보내기 완료: {engine_path}")
    return engine_path

def load_trt_model(engine_path: str):
    # YOLO(engine) 로드로 전처리+추론+NMS 사용 가능
    return YOLO(engine_path)

def single_image_e2e_speed(model, img, imgsz, conf, max_det, augment, warmup, iters, trim_ratio):
    clean_gpu()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    try:
        if hasattr(model, "to"):
            model.to(device)
    except Exception:
        pass

    torch.backends.cudnn.benchmark = True
    kwargs = dict(imgsz=imgsz, conf=conf, max_det=max_det, verbose=False, augment=augment)

    # 워밍업
    for _ in range(warmup):
        _ = model(img, **kwargs)
        if torch.cuda.is_available(): torch.cuda.synchronize()

    # 측정
    times = []
    for _ in range(iters):
        if torch.cuda.is_available(): torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model(img, **kwargs)
        if torch.cuda.is_available(): torch.cuda.synchronize()
        t1 = time.perf_counter()
        times.append(t1 - t0)

    times.sort()
    trim_n = int(len(times) * trim_ratio)
    if trim_n > 0 and 2*trim_n < len(times):
        times = times[trim_n:-trim_n]

    avg = sum(times) / len(times)
    latency_ms = avg * 1000.0
    fps = 1000.0 / latency_ms if latency_ms > 0 else 0.0
    return fps, latency_ms

def eval_map(model, imgsz=640):
    r = model.val(data=DATA, imgsz=imgsz, verbose=False)
    m50_key = "metrics/mAP50(B)" if "metrics/mAP50(B)" in r.results_dict else "metrics/mAP50"
    m95_key = "metrics/mAP50-95(B)" if "metrics/mAP50-95(B)" in r.results_dict else "metrics/mAP50-95"
    return float(r.results_dict[m50_key]), float(r.results_dict[m95_key])

def main():
    ensure_dirs()
    img = read_image(TEST_IMAGE)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'

    print(f"\n{'='*96}")
    print("Single-Image E2E Benchmark with TensorRT (Ultralytics: preprocess + forward + NMS)")
    print(f"{'='*96}")
    print(f"GPU: {gpu_name}")
    print(f"Image: {TEST_IMAGE}")
    print(f"IMGSZ_LIST={IMGSZ_LIST}, CONF={CONF}, MAX_DET={MAX_DET}, AUGMENT={AUGMENT}")
    print(f"WARMUP={WARMUP}, ITERS={ITERS}, TRIM={TRIM_RATIO}, FP16={TRT_FP16}, DYNAMIC={TRT_DYNAMIC}")
    print(f"{'='*96}\n")

    rows = []

    for tag, kind, pt_path in MODELS:
        status = "OK"
        row = {"Model": f"{tag}_TRT", "Status": ""}

        try:
            engine_path = export_to_trt(kind, pt_path)
        except Exception as e:
            status = f"EXPORT_FAIL: {e}"
            print(f"[ERROR] {tag} export: {e}")
            row["Status"] = status
            rows.append(row)
            continue

        clean_gpu(); time.sleep(0.5)

        try:
            model_trt = load_trt_model(engine_path)
        except Exception as e:
            status = f"LOAD_FAIL: {e}"
            print(f"[ERROR] {tag} load engine: {e}")
            row["Status"] = status
            rows.append(row)
            continue

        # mAP
        try:
            print(f"[{tag}] val @640 (TRT)...")
            m50, m95 = eval_map(model_trt, imgsz=640)
            row["mAP@50"] = round(m50, 5)
            row["mAP@50-95"] = round(m95, 5)
            print(f"  -> mAP@50={m50:.5f}, mAP@50-95={m95:.5f}")
        except Exception as e:
            print(f"[WARN] {tag} val() failed on TRT: {e}")
            row["mAP@50"] = None
            row["mAP@50-95"] = None
            # 계속 진행

        # 속도
        try:
            for size in IMGSZ_LIST:
                print(f"[{tag}] E2E @ {size} ...")
                fps, lat = single_image_e2e_speed(
                    model_trt, img, imgsz=size, conf=CONF, max_det=MAX_DET,
                    augment=AUGMENT, warmup=WARMUP, iters=ITERS, trim_ratio=TRIM_RATIO
                )
                print(f"  -> {fps:.1f} FPS ({lat:.2f} ms)")
                row[f"Latency_ms_{size}"] = round(lat, 2)
                row[f"FPS_{size}"] = round(fps, 1)
        except Exception as e:
            status = f"SPEED_FAIL: {e}"
            print(f"[ERROR] {tag} speed: {e}")

        row["Status"] = status
        rows.append(row)

        try:
            del model_trt
        except Exception:
            pass
        clean_gpu()

    # CSV 저장 (실패해도 Status 기록된 행이 남도록)
    out_csv = os.path.join(PROJECT, "model_single_image_multiscale_TRT.csv")
    fieldnames = ["Model", "Status", "mAP@50", "mAP@50-95"] + \
                 sum(([f"Latency_ms_{s}", f"FPS_{s}"] for s in IMGSZ_LIST), [])
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader(); writer.writerows(rows)

    print(f"\n{'='*96}")
    print(f"Summary saved: {out_csv}")
    print(f"{'='*96}\n")

    # 콘솔 요약
    header = f"{'Model':<16} {'Status':<18} {'mAP@50':<9} {'mAP@50-95':<10} " + \
             " ".join([f"{s:>7}ms {s:>6}FPS" for s in IMGSZ_LIST])
    print(header)
    print("-"*96)
    for r in rows:
        line = f"{r.get('Model',''): <16} {r.get('Status',''): <18} {str(r.get('mAP@50','')):<9} {str(r.get('mAP@50-95','')):<10} "
        for s in IMGSZ_LIST:
            line += f"{str(r.get(f'Latency_ms_{s}','')):>7} {str(r.get(f'FPS_{s}','')):>6} "
        print(line)

if __name__ == "__main__":
    main()
