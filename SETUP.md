# 대봉 프로젝트 환경 설정 가이드

강화학습 기반 상품 추천 최적화 프로젝트

## 프로젝트 개요

- **SAC (Soft Actor-Critic)**: 이산 행동 공간용 정책 기반 강화학습
- **DQN (Deep Q-Network)**: Dueling/Noisy Net 지원
- **PER (Prioritized Experience Replay)**: 우선순위 기반 경험 재현

## 요구사항

- Python 3.9 이상
- CUDA (GPU 사용 시, 선택사항)

## 환경 설정

### 1. 가상환경 생성

```bash
# venv 사용
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
# .venv\Scripts\activate   # Windows

# 또는 conda 사용
conda create -n daebong python=3.9
conda activate daebong
```

### 2. 패키지 설치

기존 `requirements.txt`에 로컬 빌드 경로가 포함되어 설치가 안 됩니다.
아래 방법 중 하나를 선택하세요:

#### 방법 A: 정리된 requirements 사용 (권장)

```bash
pip install -r requirements_clean.txt
```

#### 방법 B: 핵심 패키지만 설치

```bash
# 핵심 ML/DL 패키지
pip install torch numpy pandas scipy scikit-learn

# 시각화
pip install matplotlib seaborn

# 앙상블 모델 (선택)
pip install lightgbm xgboost

# 서빙 (API 서버 사용 시)
pip install fastapi uvicorn pydantic

# 개발 도구 (선택)
pip install jupyter tqdm
```

#### 방법 C: PyTorch 별도 설치 (GPU 사용 시)

```bash
# CUDA 버전 확인 후 적절한 버전 설치
# https://pytorch.org/get-started/locally/ 참조

# CUDA 11.8 예시
pip install torch --index-url https://download.pytorch.org/whl/cu118

# 나머지 패키지
pip install -r requirements_clean.txt
```

## 프로젝트 구조

```
daebong/
├── src/
│   ├── config.py              # 하이퍼파라미터 설정
│   ├── models/
│   │   ├── rl_model_SAC.py    # SAC Actor/Critic
│   │   ├── rl_model_DQN.py    # DQN 모델
│   │   ├── ml_price_model.py  # 가격 예측 ML 모델
│   │   └── ml_quality_model.py# 품질 예측 ML 모델
│   ├── utils/
│   │   └── replay_buffer.py   # PER 버퍼
│   └── data/
│       └── rl_dataloader.py   # 데이터 로더
├── training/
│   ├── train_rl.py            # RL 학습 스크립트
│   ├── train_ml.py            # ML 학습 스크립트
│   └── utils.py               # 학습 유틸리티
├── serving/
│   ├── main.py                # FastAPI 서버
│   ├── inference.py           # 추론 로직
│   └── model_loader.py        # 모델 로드
├── data/
│   ├── raw/                   # 원본 데이터
│   ├── processed/             # 전처리된 데이터
│   └── collectors/            # 데이터 수집기
└── notebooks/                 # Jupyter 노트북
```

## 실행 방법

### 1. RL 모델 학습

```bash
python training/train_rl.py
```

`src/config.py`에서 설정 변경:
- `MODEL_TYPE`: 'SAC' 또는 'DQN'
- `LOAD_CHECKPOINT`: 체크포인트 로드 여부
- `NUM_TRAINING_STEPS`: 학습 스텝 수

### 2. ML 모델 학습

```bash
python training/train_ml.py
```

### 3. API 서버 실행

```bash
uvicorn serving.main:app --reload
```

## 문제 해결

### torch 설치 오류

```bash
# CPU 전용 버전
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### numpy 버전 충돌

```bash
pip install numpy<2.0
```

### M1/M2 Mac (Apple Silicon)

```bash
# MPS 가속 사용
pip install torch torchvision torchaudio
```

코드에서 device 설정:
```python
device = 'mps' if torch.backends.mps.is_available() else 'cpu'
```
