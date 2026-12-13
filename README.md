# 이미지와 증상 정보를 활용한 멀티모달 AI 기반 일반피부질환 사전 선별 모델
본 프로젝트는 [SCIN Dataset](https://huggingface.co/datasets/google/scin)을 기반으로 이미지와 증상 정보를 활용하여 일반 피부질환을 사전 선별하는 멀티모달 AI 모델을 개발합니다.

모델 학습 및 평가는 **Google Colab 환경**에서 진행합니다.  
본 문서에서는 모델 실행 방법을 안내합니다. 웹서비스 실행 방법은 [Organization README](https://github.com/multimodal-skin-ai)를 참고해 주세요.


<br>

## 1 ) 데이터셋 준비

**Google Drive 공유 폴더 연결**
  
   전처리된 데이터셋, 이미지 임베딩 및 모델 학습에 필요한 파일이 저장된 [Google Drive 공유 폴더](https://drive.google.com/drive/folders/1lNW6DgNF92QDuI56RPHqUYA0uIZX4TaO?usp=sharing)를 내 드라이브에 바로가기로 추가합니다.
   
   a. 공유 폴더 이름 클릭  
   b. **정리 → 비로가기 추가** 클릭  
   c. **모든 위치 → 내 드라이브 → 추가** 클릭  
   
  <img width="500" alt="image" src="https://github.com/user-attachments/assets/b586aa36-b86a-4358-8197-7923b9f36590" />
  <img width="500" alt="image" src="https://github.com/user-attachments/assets/af6731da-03df-4e69-ae19-57c8258c2a79" />



<br>  <br> 
## 2 ) 이미지 단독 모델 실행

Google Derm Foundation을 통해 사전에 추출한 이미지 임베딩을 활용하여 10개 피부질환을 분류하는 모델을 학습하고 평가합니다.

[이미지 단독 모델 학습 및 평가 Colab 노트북](https://colab.research.google.com/drive/1VoOmEk4PUYlazpa8ieVkUJWWxfiu8hUy?usp=sharing#scrollTo=qRA451olKcxO)

노트북에는 다음 과정이 포함되어 있으며, 각 셀을 순서대로 실행하면 됩니다.

- Google Drive 마운트
- GitHub 저장소 Clone
- 데이터 및 모델 저장 경로 설정
- 이미지 단독 모델 학습
- 이미지 단독 모델 테스트

학습 과정에서는 Validation Macro F1을 기준으로 최적의 모델을 저장합니다.
이미 학습된 모델이 outputs/derm_top10/derm_top10_best.pt에 저장되어 있으므로, 기존 모델을 활용하는 경우 학습 과정을 생략할 수 있습니다.

<br>

## 3 ) 멀티모달 모델 실행 방법
### 3-1. 멀티모달 모델 학습 (C24)
C24(Bias-Controlled Adaptive Residual Fusion)는 Derm Top-10의 케이스별 이미지 예측과 34개 메타데이터 피처를 결합합니다. 저장된 이미지 예측을 사용해 융합 단계만 학습하므로 Colab CPU 런타임에서 실행할 수 있습니다.

[멀티모달 모델 학습 Colab 노트북](https://colab.research.google.com/drive/1GdkkQd7mqrXvJ1ZGuSvpHxaAZgH8zDYL)

노트북의 학습 셀을 실행하면 되며, 결과는 `c24_bias_controlled_v2/`에 저장됩니다.
웹 연동과 아래 검증에 사용한 모델은 `c24_trainfit_candidate.joblib`의 `BC_partial_balanced` 설정입니다.


### 3-2. 멀티모달 모델 테스트 (C24)

[멀티모달 모델 테스트 Colab 노트북](https://colab.research.google.com/drive/1Ghdpl0m4fqRM3CEqHoQ0MLqYlgUI_H5-#scrollTo=22269be2)

`gated_common256_validation.npz`에 저장된 Derm 예측과 메타데이터를 학습된 C24 모델에 입력한 뒤, `c25_validation_predictions.npz`의 케이스별 출력과 비교합니다.



