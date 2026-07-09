# gwmr — Gravity-World Motion Recovery

단안 비디오에서 중력 정렬(world-grounded) 인체 모션을 복원하는 방법의 **클린룸 재구현**입니다.
알고리즘은 공개 논문만을 근거로 독자 작성되었습니다:

> Shen et al., *World-Grounded Human Motion Recovery via Gravity-View
> Coordinates*, SIGGRAPH Asia 2024. arXiv:2409.06662

원저자 코드(zju3dv/GVHMR)는 **참조하지 않았으며**, 본 저장소는 Apache-2.0
라이센스입니다. SMPL/SMPL-X 등 제한 라이센스 바디 모델에 의존하지 않도록
출력을 **관절 회전 + 자체 정의 스켈레톤의 3D 관절 좌표**로 대체했습니다.

## 구성

| 파일 | 내용 | 논문 근거 |
|---|---|---|
| `gwmr/gv_coords.py` | GV 좌표계 구성 (y=중력, x=y×view, z=x×y), GV₀ 기준 세계계 복원, 중력축 yaw 제약 합성, root velocity 롤아웃 | Sec. 3.1 |
| `gwmr/model.py` | RoPE relative transformer + 멀티태스크 MLP 헤드, 추론 시 receptive-field 마스크(슬라이딩 윈도우 없이 무한 길이 병렬 추론) | Sec. 3.2 |
| `gwmr/postprocess.py` | stationary 확률 기반 발 미끄러짐/궤적 보정 (수치 레시피는 논문에 미기재 → 독자 설계, 주석에 명시) | Sec. 3.2 |
| `gwmr/skeleton.py` | 라이센스 프리 24관절 스켈레톤 + FK. 본 오프셋은 일반 인체측정값 — 자유 수정 | (SMPL 대체) |
| `gwmr/losses.py` | 회전 geodesic + L1 + BCE 멀티태스크 손실 | Sec. 3.2 |
| `gwmr/pipeline.py` | 전처리 플러그인 → 네트워크 → 세계계 복원 → 후처리 전체 흐름 | Fig. 3 |
| `tests_smoke.py` | 수학 검증(GV 직교성, 중력→+y 매핑, yaw 사영) + 전체 forward/backward | — |

## 사용

```python
import torch
from gwmr import MotionRecoveryPipeline

pipe = MotionRecoveryPipeline().eval()
motion = pipe(
    kp2d=kp2d,          # (B, T, 17, 3)  2D 키포인트 (x, y, conf)
    bbox=bbox,          # (B, T, 3)      bbox center+scale
    img_feat=feat,      # (B, T, F)      백본 이미지 피처
    static_camera=True, # 골프 시뮬레이터처럼 고정 카메라면 VO 불필요
)
motion.joints_world   # (B, T, 24, 3) 중력 정렬 세계 좌표 관절 궤적
motion.orient_world   # (B, T, 3, 3)
motion.stationary     # (B, T, 4) 양발/양손 접지 확률
```

## 라이센스 클리어를 위해 사용자가 채워야 할 것

1. **전처리 모델** — 사람 검출/2D 포즈/이미지 피처는 Apache/MIT 계열로 선택
   (예: RT-DETR, YOLOX). AGPL인 YOLOv8은 상용 시 피할 것.
2. **학습 데이터** — 원 논문의 AMASS/BEDLAM/H36M/3DPW는 대부분 연구 전용.
   자체 촬영 + 마커 모캡, 상용 라이센스 모캡, 또는 Unity/Blender 합성
   데이터로 GT(관절 회전·세계 궤적·접지 라벨)를 구축해 재학습 필요.
3. **가중치** — 공개 GVHMR 체크포인트는 비상업용이므로 절대 로드하지 말 것.

## 클린룸 기록

- 참조 자료: arXiv:2409.06662 본문(HTML), RoPE·6D 회전 표현 등 인용 논문.
- 미참조: zju3dv/GVHMR 저장소의 소스, config, 이슈 스니펫 일체.
- 논문에 명시되지 않은 디테일(후처리 수치, 손실 가중치, 초기화)은 독자
  설계했으며 해당 파일 주석에 표기 — 이 기록 자체가 독립 구현의 증거입니다.

이 문서는 법률 자문이 아니며, 상용 배포 전 지재권 전문가 검토를 권합니다.
