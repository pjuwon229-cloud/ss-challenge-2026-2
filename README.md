# 2026 신호 및 시스템 음성 잡음 제거 챌린지 제출

- **팀명:** 10사기
- **제출 회차:** 2차 챌린지 2회차
- **제출 커밋 해시:** `[코드 업로드 후 확인한 7자리 커밋 해시]`

## 1. 알고리즘 개요
서로 다른 구조의 두 16 kHz 음성 향상 모델을 파형(Waveform) 수준에서 가중 결합하는 앙상블 파이프라인을 구성했습니다.
- **Model 1 (`MossFormerGAN-SE-16K` Fine-tuned, 비중 0.35):** ClearerVoice-Studio의 사전학습 모델을 기반으로, 2~6.5 kHz 음성 핵심 대역 가중치와 과소추정 페널티를 반영한 비대칭 STFT 손실 함수로 과제 Train 데이터셋에 3 Epoch 미세조정(`weights/mossformer_vrn1.pt`).
- **Model 2 (`MP-SENet g_best_dns`, 비중 0.65):** 크기(Magnitude)와 위상(Phase) 스펙트럼을 병렬로 동시 복원하는 DNS 사전학습 모델(`weights/mpsenet_g_best_dns`)을 결합하여, 미지 잡음에 대한 일반화 성능과 지각적 음질(PESQ-WB)을 극대화.
- **메모리 안전 추론:** 두 모델을 순차적으로 로드·추론하고 각 단계 종료 시 VRAM 캐시를 해제하며, 출력 오디오의 샘플링 주파수(16 kHz), 채널 수(모노), 샘플 수를 입력과 정확히 일치시킵니다.

## 2. 패키지 설치 방법
```bash
pip install -r requirements.txt