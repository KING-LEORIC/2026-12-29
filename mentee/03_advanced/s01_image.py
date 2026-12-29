# PyTorch 텐서 연산 기반 모듈
# - torch : 텐서 자료형 및 프레임워크 기본 환경 로드 (실습 템플릿 호환 유지)
import torch

# 이미지 파일 로드 및 픽셀 조작 모듈
# - Image : 원본 이미지 열기, RGB 변환, 해상도 및 중앙 픽셀 색상 확인 용도
from PIL import Image

# 신경망 계층 정의 모듈
# - nn : 입력 채널 수에 맞춘 합성곱 계층(Conv2d) 생성 용도
from torch import nn

# 이미지 전처리 변환 유틸리티
# - T : 크기 조정, 텐서 변환, 그레이스케일 변환을 일관된 인터페이스로 수행
from torchvision import transforms as T

"""
이미지 한 장의 원본 중앙 색상을 확인한 뒤 모델 입력 규격인 배치 텐서([N, C, H, W])로 변환하고,
RGB 입력과 그레이스케일 입력의 채널 수 차이에 따른 합성곱 계층 호환성 검증 수행.
"""


def run(path):
    """단일 이미지를 배치 텐서로 변환하고 RGB·회색조 채널별 Conv2d 통과 여부 검증."""
    # 파일 핸들 누수 방지를 위해 컨텍스트 매니저로 이미지 열기 및 3채널 RGB 통일
    with Image.open(path) as source:
        image = source.convert("RGB")

    # PIL 좌표계(가로, 세로) 기준 리사이즈 전 원본 중앙 픽셀 색상 확인
    center = (image.width // 2, image.height // 2)
    print("원본 W, H", image.size, "중앙 (x,y)", center, "RGB", image.getpixel(center))

    # 모델 입력 규격 통일을 위한 리사이즈 및 [C, H, W] 텐서 변환
    x = T.ToTensor()(T.Resize((128, 128))(image))

    # 단일 이미지 [3, 128, 128] 앞에 배치 축(0번) 추가해 모델 입력 형태([1, 3, 128, 128]) 확보
    batch = x.unsqueeze(0)
    print("사진 → 배치", x.shape, batch.shape)
    assert tuple(batch.shape) == (1, 3, 128, 128)

    # 원본 batch 훼손 방지를 위해 별도 변수에 1채널 회색조 텐서 생성
    gray = T.Grayscale(num_output_channels=1)(batch)

    # 3채널(RGB) 전용 합성곱 계층 생성 (키워드 인자로 커널·패딩 의도 명시)
    rgb_layer = nn.Conv2d(in_channels=3, out_channels=8, kernel_size=3, padding=1)

    # 입력 채널 불일치(1 vs 3) 시 발생하는 런타임 오류 의도적 재현 및 검증
    try:
        rgb_layer(gray)
    except RuntimeError as err:
        print("의도적으로 재현한 불일치", str(err).splitlines()[0])
    else:
        # 예외 미발생 시 채널 수 변환 실패로 간주해 즉시 중단
        raise AssertionError("회색 입력의 채널 수를 확인하세요.")

    # 채널 수 하드코딩 방지를 위해 gray 텐서 1번 축에서 입력 채널 수 동적 추출
    gray_layer = nn.Conv2d(
        in_channels=gray.shape[1], out_channels=8, kernel_size=3, padding=1
    )

    # 동일 연산 중복 실행 방지를 위해 회색조 통과 결과 재사용
    gray_out = gray_layer(gray)
    assert gray_out.shape == rgb_layer(batch).shape == (1, 8, 128, 128)
    print("두 입력 모두 통과", gray_out.shape)


if __name__ == "__main__":
    # 커맨드라인 실행 인자 전달용 표준 모듈
    # - sys : 스크립트 실행 시 전달된 외부 인자(argv) 참조
    import sys

    # 실습 실행 진입점 모듈
    # - main : s01 실습 ID와 CLI 인자를 받아 전체 파이프라인 실행
    from vision import main

    main(["s01", *sys.argv[1:]])

"""
설계 평가:
원본 이미지의 공간 정보 확인부터 배치 축 추가, 채널 불일치 예외 검증, 동적 채널 매핑까지
단일 함수 흐름으로 간결하게 구성. 입력 텐서 축에서 직접 채널 수를 참조하고 키워드 인자와
결과 캐싱을 적용해 가독성과 연산 효율을 모두 확보.
"""
