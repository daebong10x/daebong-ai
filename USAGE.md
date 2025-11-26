# 대봉 프로젝트 실행 가이드

## 1. 실행 명령어

| 목적 | 명령어 |
|------|--------|
| RL 모델 학습 | `python training/train_rl.py` |
| ML 모델 학습 (가격) | `python training/train_ml.py --model price` |
| ML 모델 학습 (품질) | `python training/train_ml.py --model quality` |
| ML 모델 전체 학습 | `python training/train_ml.py --model all` |
| API 서버 실행 | `uvicorn serving.main:app --reload` |

---

## 2. Input (입력 데이터)

```
data/raw/
├── dummy_data_100.json           # RL 학습용 (state, action, reward)
├── 농넷_시장별_사과가격.csv        # ML 가격 예측용
├── 초창패개발_데이터_판매데이터.csv  # ML 품질 예측용
├── 초창패개발_데이터_CS데이터.csv   # ML 품질 예측용 (CS=클레임)
└── weather_data.json             # ML 공통 피처 (날씨)
```

### RL 데이터 구조 (`dummy_data_100.json`)

```json
{
  "state_t": {
    "user_profile": {
      "user_group_vector": [1, 0]
    },
    "session_history": {
      "session_click_count": 0,
      "last_clicked_item_vector": [0.0, ...],
      "category_affinity_vector": [0.0, ...]
    },
    "candidate_item_info": {
      "item_id": "P-1047",
      "predicted_price": 12900,
      "lead_time": 2,
      "predicted_quality": 0.8,
      "promotion": 0
    }
  },
  "action_t": 0,
  "reward_ingredients": {
    "clicked": 0,
    "page_view_time_sec": 15,
    "purchased": 0
  },
  "next_state_t_plus_1": { ... },
  "done": false
}
```

| 필드 | 설명 |
|------|------|
| `state_t` | 현재 상태 (유저 프로필 + 세션 히스토리 + 후보 상품 정보) |
| `action_t` | 행동 (0=미추천, 1=추천) |
| `reward_ingredients` | 보상 계산 재료 (클릭, 체류시간, 구매 여부) |
| `next_state_t_plus_1` | 다음 상태 |
| `done` | 에피소드 종료 여부 |

---

## 3. Output (학습된 가중치)

```
model_register/
├── rl_model/
│   ├── checkpoint_ep1000.pth     # RL 체크포인트
│   ├── checkpoint_ep2000.pth
│   ├── ...
│   └── checkpoint_ep9000.pth
│
└── ml_model/
    ├── price_ensemble_*_lgb.pkl       # 가격 예측 LightGBM
    ├── price_ensemble_*_xgb.pkl       # 가격 예측 XGBoost
    ├── price_ensemble_*_rf.pkl        # 가격 예측 RandomForest
    ├── price_ensemble_*_weights.pkl   # 앙상블 가중치
    ├── price_ensemble_*_features.pkl  # 피처 목록
    │
    ├── quality_ensemble_*_lgb.pkl     # 품질 예측 LightGBM
    ├── quality_ensemble_*_xgb.pkl     # 품질 예측 XGBoost
    ├── quality_ensemble_*_rf.pkl      # 품질 예측 RandomForest
    ├── quality_ensemble_*_gb.pkl      # 품질 예측 GradientBoosting
    └── quality_ensemble_*_features.pkl
```

### RL 체크포인트 내용 (DQN)

```python
{
    'episode': 1000,
    'total_steps': 1000,
    'q_main_state_dict': ...,        # Q-Network 가중치
    'q_main_optimizer_state_dict': ...
}
```

### RL 체크포인트 내용 (SAC)

```python
{
    'episode': 1000,
    'total_steps': 1000,
    'actor_state_dict': ...,         # Actor 가중치
    'critic1_state_dict': ...,       # Critic1 가중치
    'critic2_state_dict': ...,       # Critic2 가중치
    'log_alpha': ...                 # 온도 파라미터
}
```

---

## 4. 전체 플로우

```
┌─────────────────────────────────────────────────────────────┐
│                        학습 단계                            │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│   data/raw/*.csv, *.json                                   │
│            │                                                │
│            ▼                                                │
│   ┌────────────────────┐    ┌────────────────────┐        │
│   │ train_ml.py        │    │ train_rl.py        │        │
│   │ --model all        │    │                    │        │
│   └────────────────────┘    └────────────────────┘        │
│            │                          │                    │
│            ▼                          ▼                    │
│   model_register/ml_model/   model_register/rl_model/     │
│   *.pkl (ML 가중치)          *.pth (RL 가중치)            │
│                                                             │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                        서빙 단계                            │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│   uvicorn serving.main:app --reload                        │
│            │                                                │
│            ▼                                                │
│   http://127.0.0.1:8000/docs  (Swagger API 문서)           │
│                                                             │
│   ┌─────────────────────────────────────────────────────┐  │
│   │ POST /predict_price        → 가격 예측              │  │
│   │ POST /predict_quality_rate → 품질(하자율) 예측      │  │
│   │ POST /predict_q_values     → RL 추천 점수(Q-value)  │  │
│   └─────────────────────────────────────────────────────┘  │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

---

## 5. 설정 변경 (`src/config.py`)

```python
# 모델 타입 선택
MODEL_TYPE = 'DQN'          # 'SAC' 또는 'DQN'

# 체크포인트 로드
LOAD_CHECKPOINT = False     # True면 기존 체크포인트 이어서 학습
CHECKPOINT_FILE_TO_LOAD = 'checkpoint_ep9000.pth'

# 학습 파라미터
NUM_TRAINING_STEPS = 10000
BATCH_SIZE = 32
GAMMA = 0.99                # 할인율
TAU = 0.01                  # Target Network 소프트 업데이트 비율

# 네트워크 구조
OBS_DIM = 50                # State 차원
ACTION_DIM = 2              # Action 차원 (추천/미추천)
HIDDEN_DIMS = [64, 64]      # Hidden Layer 크기

# 저장 주기
LOG_INTERVAL = 100          # 로그 출력 주기
SAVE_INTERVAL = 1000        # 체크포인트 저장 주기
```

---

## 6. 빠른 시작

```bash
# 1. 환경 설정
cd /path/to/daebong
source .venv/bin/activate
pip install -r requirements_clean.txt

# 2. ML 모델 학습 (가격 + 품질)
python training/train_ml.py --model all

# 3. RL 모델 학습
python training/train_rl.py

# 4. API 서버 실행
uvicorn serving.main:app --reload

# 5. API 테스트
# 브라우저에서 http://127.0.0.1:8000/docs 접속
```

---

## 7. API 사용 예시

### 가격 예측 (30개 피처 필요)

**필수 피처 목록:**
```
year, month, day, dayofweek, quarter, weekofyear,
is_spring, is_summer, is_fall, is_winter,
도매시장_encoded, 품종_encoded, 산지-광역시도_encoded, 산지-시군구_encoded, 등급_encoded,
avgRhm, minTa, maxTa, avgTa, sumRn, avgWs,
total_trade_volume_log, total_trade_amount_log,
price_lag_7d, price_std_7d, price_lag_14d, price_std_14d, price_lag_30d, price_std_30d, price_change_7d
```

**요청 예시:**
```bash
curl -X POST "http://127.0.0.1:8000/predict_price" \
  -H "Content-Type: application/json" \
  -d '{
  "features": {
    "year": 2025,
    "month": 11,
    "day": 26,
    "dayofweek": 2,
    "quarter": 4,
    "weekofyear": 48,
    "is_spring": 0,
    "is_summer": 0,
    "is_fall": 1,
    "is_winter": 0,
    "도매시장_encoded": 0,
    "품종_encoded": 1,
    "산지-광역시도_encoded": 0,
    "산지-시군구_encoded": 0,
    "등급_encoded": 1,
    "avgRhm": 65.0,
    "minTa": 5.0,
    "maxTa": 15.0,
    "avgTa": 10.0,
    "sumRn": 0.0,
    "avgWs": 2.5,
    "total_trade_volume_log": 8.5,
    "total_trade_amount_log": 15.0,
    "price_lag_7d": 25000,
    "price_std_7d": 1500,
    "price_lag_14d": 24000,
    "price_std_14d": 2000,
    "price_lag_30d": 23000,
    "price_std_30d": 2500,
    "price_change_7d": 0.05
  }
}'
```

**응답:**
```json
{"predicted_price": 24500.75}
```

---

### 품질(하자율) 예측 (27개 피처 필요)

**필수 피처 목록:**
```
수량, 공급가격, seller_cs_rate, company_cs_rate,
year, month, day, dayofweek, quarter,
is_spring, is_summer, is_fall, is_winter,
avgRhm, minTa, maxTa, avgTa, sumRn, avgWs,
product_weight, price_log, price_per_kg,
셀러코드_encoded, 업체명_encoded,
cs_rate_7d, cs_rate_14d, cs_rate_30d
```

**요청 예시:**
```bash
curl -X POST "http://127.0.0.1:8000/predict_quality_rate" \
  -H "Content-Type: application/json" \
  -d '{
  "features": {
    "수량": 100,
    "공급가격": 50000,
    "seller_cs_rate": 0.02,
    "company_cs_rate": 0.015,
    "year": 2025,
    "month": 11,
    "day": 26,
    "dayofweek": 2,
    "quarter": 4,
    "is_spring": 0,
    "is_summer": 0,
    "is_fall": 1,
    "is_winter": 0,
    "avgRhm": 65.0,
    "minTa": 5.0,
    "maxTa": 15.0,
    "avgTa": 10.0,
    "sumRn": 0.0,
    "avgWs": 2.5,
    "product_weight": 10.0,
    "price_log": 10.82,
    "price_per_kg": 5000,
    "셀러코드_encoded": 0,
    "업체명_encoded": 0,
    "cs_rate_7d": 0.01,
    "cs_rate_14d": 0.015,
    "cs_rate_30d": 0.02
  }
}'
```

**응답:**
```json
{"predicted_quality_rate": 0.249}
```
→ 약 25% 하자 발생 확률

---

### RL Q-value 예측

**요청 예시:**
```bash
curl -X POST "http://127.0.0.1:8000/predict_q_values" \
  -H "Content-Type: application/json" \
  -d '{
  "user_profile": {
    "user_group_vector": [1, 0]
  },
  "session_history": {
    "last_clicked_item_vector": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "session_click_count": 3,
    "session_total_view_time": 120,
    "category_affinity_vector": [0.5, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.1]
  },
  "candidate_item_info": {
    "item_id": "P-1234",
    "predicted_price": 15000,
    "lead_time": 2,
    "predicted_quality": 0.85,
    "promotion": 1
  }
}'
```

**응답:**
```json
{
  "q_not_recommend": -59.30,
  "q_recommend": -66.25
}
```
→ `q_not_recommend`가 더 높으면 미추천, `q_recommend`가 더 높으면 추천

---

## 8. 피처 설명

### 가격 예측 피처

| 피처 | 설명 | 예시 값 |
|------|------|--------|
| `year`, `month`, `day` | 날짜 | 2025, 11, 26 |
| `dayofweek` | 요일 (0=월, 6=일) | 2 |
| `quarter` | 분기 (1~4) | 4 |
| `weekofyear` | 연간 주차 | 48 |
| `is_spring/summer/fall/winter` | 계절 플래그 | 0 or 1 |
| `도매시장_encoded` | 도매시장 (라벨인코딩) | 0 |
| `품종_encoded` | 사과 품종 (라벨인코딩) | 1 |
| `avgTa`, `minTa`, `maxTa` | 평균/최저/최고 기온 | 10.0, 5.0, 15.0 |
| `avgRhm` | 평균 습도 (%) | 65.0 |
| `sumRn` | 강수량 (mm) | 0.0 |
| `avgWs` | 평균 풍속 (m/s) | 2.5 |
| `price_lag_7d/14d/30d` | 7/14/30일 전 평균 가격 | 25000 |
| `price_std_7d/14d/30d` | 7/14/30일 가격 표준편차 | 1500 |
| `price_change_7d` | 7일간 가격 변동률 | 0.05 |

### 품질 예측 피처

| 피처 | 설명 | 예시 값 |
|------|------|--------|
| `수량` | 주문 수량 | 100 |
| `공급가격` | 공급 가격 (원) | 50000 |
| `seller_cs_rate` | 셀러별 CS 발생률 | 0.02 |
| `company_cs_rate` | 업체별 CS 발생률 | 0.015 |
| `product_weight` | 상품 무게 (kg) | 10.0 |
| `price_log` | log(공급가격) | 10.82 |
| `price_per_kg` | kg당 가격 | 5000 |
| `cs_rate_7d/14d/30d` | 최근 7/14/30일 CS 발생률 | 0.01 |
