# 이미지와 증상 정보를 활용한 멀티모달 AI 기반 일반피부질환 사전 선별 모델
본 프로젝트는 [SCIN Dataset](https://huggingface.co/datasets/google/scin)을 기반으로 이미지와 증상 정보를 활용하여 일반 피부질환을 사전 선별하는 멀티모달 AI 모델을 개발합니다.

모델 학습 및 평가는 **Google Colab 환경**에서 진행합니다.  
자세한 실행 방법은 아래 README에 정리했으며, 코드를 간편하게 실행할 수 있도록 별도의 [Google Colab 노트북](https://colab.research.google.com/drive/1VoOmEk4PUYlazpa8ieVkUJWWxfiu8hUy?usp=sharing)도 공유합니다.


<br>

## 1 ) 데이터셋 및 실행 환경 준비


1. **Google Drive 공유 폴더 연결**
  
   전처리된 CSV 및 이미지 데이터가 저장된 [Google Drive 공유 폴더](https://drive.google.com/drive/folders/1lNW6DgNF92QDuI56RPHqUYA0uIZX4TaO?usp=sharing)를 내 드라이브에 바로가기로 추가합니다.
   
   a. 공유 폴더 이름 클릭  
   b. **정리 → 비로가기 추가** 클릭  
   c. **모든 위치 → 내 드라이브 → 추가** 클릭  
   
  <img width="500" alt="image" src="https://github.com/user-attachments/assets/b586aa36-b86a-4358-8197-7923b9f36590" />
  <img width="500" alt="image" src="https://github.com/user-attachments/assets/af6731da-03df-4e69-ae19-57c8258c2a79" />
  

2. **GPU 런타임 설정**  
  
   Google Colab 상단 메뉴에서 런타임 → 런타임 유형 변경 → T4 GPU → 저장을 선택합니다.


3. **Google Drive 마운트**

```
   from google.colab import drive
   drive.mount('/content/drive')
  ```
<br> 

4. **GitHub 저장소 Clone**
```
    !git clone https://github.com/multimodal-skin-ai/data.git
    %cd data
```


<br>  <br> 
## 2 ) 모델 학습 및 평가

#### 2-0. 이미지 데이터 준비  
이미지 로딩 속도를 개선하기 위해 Google Drive에 저장된 이미지 데이터를 Colab 로컬 저장소로 복사합니다.
```
!cp -r "/content/drive/MyDrive/데이터사이언스응용 - 고양이 팀/image" /content/images
```

### 2-1. 이미지 단독 모델 학습
이미 학습된 모델이 outputs/image_best.pt에 저장되어 있으므로, 모델 학습 과정을 생략할 수 있습니다.
```
!python -m training.train \
  --data-csv "/content/drive/MyDrive/데이터사이언스응용 - 고양이 팀/integration/final_integrated_dataset.csv" \
  --image-root "/content/images" \
  --mode image \
  --class-weighting
```
학습 과정에서는 Validation Macro F1을 기준으로 최적 모델을 저장합니다.

<br>

### 2-2. 이미지 단독 모델 테스트
```
!python -m evaluation.evaluate \
    --test-csv "/content/drive/MyDrive/데이터사이언스응용 - 고양이 팀/integration/final_integrated_dataset.csv" \
    --checkpoint "outputs/image_best.pt" \
    --robustness-root "/content/images/test_images" \
    --batch-size 16 \
    --output-dir outputs/evaluation
```
원본 이미지, 해상도 저하 이미지, 블러 적용 이미지, 밝기 저하 이미지에서 각각 Accuracy와 Macro F1을 측정하고, 원본 이미지 대비 Macro F1 감소폭을 비교하여 강건성을 평가합니다.

<br>

### 2-3. 멀티모달 모델 학습 (C24)
C24(Bias-Controlled Adaptive Residual Fusion)는 Derm Top-10의 케이스별 이미지 예측과 34개 메타데이터 피처를 결합합니다. 저장된 이미지 예측을 사용해 융합 단계만 학습하므로 Colab CPU 런타임에서 실행할 수 있습니다.

1. 팀 Google Drive를 Colab에 마운트하고 `C24_Bias_Controlled_Adaptive_Residual_Fusion.ipynb`를 엽니다.
2. `gated_common256_train.npz`와 `residual_final_train_oof.joblib`이 같은 폴더에 있는지 확인합니다.
3. 노트북의 학습 셀을 실행합니다. 확정 레이블이 있는 Train 데이터 871건을 사용합니다.
4. 결과는 `c24_bias_controlled_v2/`에 저장됩니다. 웹 연동과 아래 검증에 사용한 모델은 `c24_trainfit_candidate.joblib`의 `BC_partial_balanced` 설정입니다.


### 2-4. 멀티모달 모델 테스트 (C24)
`gated_common256_validation.npz`에 저장된 Derm 예측과 메타데이터를 학습된 C24 모델에 입력한 뒤, `c25_validation_predictions.npz`의 케이스별 출력과 비교합니다.

| 모델 | Validation Macro F1 (178건) |
| --- | ---: |
| Derm Top-10 이미지 단독 | 0.633193 |
| C24 메타데이터 융합 | 0.631157 |

---

## 3. RESKUE 웹서비스 실행 방법

RESKUE는 피부 이미지와 증상 정보를 입력받아 피부질환을 사전 선별하는 연구용 AI 웹서비스입니다.

React 프론트엔드, FastAPI 백엔드 및 Google Derm Foundation 기반 이미지 분류 모델로 구성되어 있습니다.

### 3-1. 주요 기능

- 피부 이미지 업로드
- 증상, 발생 부위, 피부 표면 특징 및 지속 기간 입력
- Derm Foundation 기반 10개 피부질환 분류
- 예측 점수 및 상위 질환 표시
- Occlusion Sensitivity 기반 모델 설명 시각화
- 데스크톱 및 모바일 반응형 UI

현재 실행 중인 모델은 이미지 단독 모델로, 입력한 증상 및 기타 메타데이터는 예측에 사용되지 않습니다.

### 3-2. 실행 환경

- Python 3.11
- Node.js 및 npm
- Git
- Hugging Face 계정
- Google Derm Foundation 모델 접근 권한

### 3-3. 백엔드 설치 및 실행

먼저 저장소를 다운로드합니다.

```bash
git clone https://github.com/multimodal-skin-ai/data.git
cd data
```

Python 가상환경을 생성하고 활성화합니다. (macOS 기준)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

필요한 라이브러리를 설치합니다.

```bash
python -m pip install -r backend/requirements.txt
python -m pip install -r backend/requirements-derm.txt
```

### 3-4. Hugging Face 모델 인증

Derm Foundation 모델은 접근 권한이 필요한 모델입니다.

1. https://huggingface.co/google/derm-foundation 에 접속합니다.
2. Hugging Face 계정으로 로그인합니다.
3. 모델 이용약관에 동의하고 접근 권한을 받습니다.
4. 터미널에서 아래 명령어로 로그인합니다.

```bash
hf auth login
```

브라우저 인증을 완료한 후 로그인 상태를 확인합니다.

```bash
hf auth whoami
```

Hugging Face 토큰은 GitHub에 업로드하지 않습니다.

### 3-5. 백엔드 서버 실행

```bash
MPLBACKEND=Agg RESKUE_MODEL=derm_top10 RESKUE_EXPLAIN=1 python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

서버 실행 후 다음 주소에서 정상 작동 여부를 확인합니다.

- 서버 상태: http://127.0.0.1:8000/health
- API 문서: http://127.0.0.1:8000/docs

정상 실행 시 다음과 같은 응답이 표시됩니다.

```json
{
  "status": "ok",
  "model": "derm_top10",
  "metadataUsed": false,
  "numClasses": 10
}
```

### 3-6. 프론트엔드 실행

새 터미널을 열고 프론트엔드 저장소를 다운로드합니다.

```bash
git clone https://github.com/multimodal-skin-ai/frontend.git
cd frontend
```

필요한 패키지를 설치합니다.

```bash
npm install
```

개발 서버를 실행합니다.

```bash
npm run dev
```

브라우저에서 아래 주소로 접속합니다.

http://localhost:5173/

프론트엔드와 백엔드 서버는 동시에 실행되어 있어야 합니다.

### 3-7. 모델 설명 시각화

본 프로젝트에서는 Grad-CAM 대신 Occlusion Sensitivity 기법을 사용합니다.

Occlusion Sensitivity는 이미지의 특정 영역을 순차적으로 가리고 예측 점수의 변화를 분석하여 모델의 예측에 영향을 미치는 영역을 시각화합니다.

시각화 결과는 모델 판단을 해석하기 위한 참고 자료이며 실제 질환 부위나 의학적 진단 근거를 확정하지 않습니다.

### 3-8. 주의사항

- 본 서비스는 연구 및 교육 목적으로 개발되었습니다.
- AI 모델의 예측 점수는 실제 질환 발생 확률이 아닙니다.
- 의료 전문가의 진단을 대체하지 않습니다.
- 첫 실행 시 Derm Foundation 모델 다운로드가 필요할 수 있습니다.
- Occlusion Sensitivity 생성에는 추가적인 추론 시간이 소요됩니다.
- 모델 파일, 인증 토큰 및 개인 의료 이미지를 공개 저장소에 임의로 업로드하지 마세요.

### 관련 저장소

- Frontend: https://github.com/multimodal-skin-ai/frontend
- Model & Backend: https://github.com/multimodal-skin-ai/data

