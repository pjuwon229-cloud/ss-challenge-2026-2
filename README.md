# 2026 신호 및 시스템 2차 챌린지 — 3-Model Speech Enhancement Ensemble

## 1. 제출 정보
* **팀명:** 10사기
* **제출 회차:** 2차 챌린지 2회차
* **코드 커밋 해시(Commit Hash):** `f88a5d5`

## 2. 제안 방법 요약
서로 다른 구조적 특성을 가진 3종의 16 kHz 음성 향상 모델을 결합한 파형 앙상블 파이프라인을 구성했습니다.
1. **MossFormerGAN-SE-16K** (`weights/mossformer_vrn1.pt`): 챌린지 학습 데이터로 파인튜닝한 T-F 도메인 Transformer+GAN 모델
2. **MP-SENet** (`weights/mpsenet_g_best_dns`): 크기(Magnitude)와 위상(Phase) 스펙트럼을 병렬 복원하는 DNS 사전학습 모델
3. **TF-Locoformer** (`weights/tflocoformer_dns.pth`): Dual-path Time-Frequency Transformer와 Local Conv를 결합한 DNS-Interspeech2020 사전학습 모델 (`standalone` 단독 추론 모듈 적용)

### 블라인드 스케일 보정 및 앙상블
* `TF-Locoformer`는 입력 정규화 구조 특성상 시간 지연은 0샘플(`lag=0`)이지만 출력 진폭 스케일이 미세하게 축소되는 경향이 있어, 테스트 입력만으로 동작하는 **Blind Least-Squares 스케일 정합**($\beta = \frac{\langle y_{\text{ref}}, y_{\text{tf}} \rangle}{\|y_{\text{tf}}\|^2}$, $y_{\text{ref}} = 0.35\,y_{\text{moss}} + 0.65\,y_{\text{mp}}$)을 적용했습니다.
* 최종 가중치 조합: **`0.175 × MossFormerGAN + 0.325 × MP-SENet + 0.500 × TF-Locoformer(calibrated)`**

## 3. 패키지 설치 및 실행 방법
```bash
pip install -r requirements.txt
python denoise.py --input input --output output
