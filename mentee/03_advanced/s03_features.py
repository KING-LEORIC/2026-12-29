# PyTorch 텐서 연산 및 추론 제어 모듈
# - torch : 검증용 순전파에서 기울기 추적 비활성화 용도
import torch

# 이미지 파일 로드 및 색공간 변환 모듈
# - Image : 원본 이미지를 열고 3채널 RGB로 통일하기 위한 용도
from PIL import Image

# 신경망 계층 및 함수형 연산 모듈
# - nn : 합성곱·풀링·평탄화·선형 계층 구성 및 특징 맵 보간(interpolate) 수행
from torch import nn

# 이미지 전처리 변환 유틸리티
# - T : 리사이즈 및 텐서 변환 수행
from torchvision import transforms as T

"""
동일한 합성곱 특징 맵([1, 8, 128, 128])에 대해 단순 평탄화(Flatten) 분류기와
전역 평균 풀링(GAP) 분류기의 파라미터 수와 해상도 변경(224×224) 대응 여부 비교 검증.
"""


def run(path):
    """두 분류 헤드(flat·gap)의 파라미터 수 집계 및 입력 해상도 변화 호환성 검증."""
    # 파일 핸들 누수 방지를 위한 컨텍스트 매니저 사용 및 [1, 3, 128, 128] 입력 배치 구성
    with Image.open(path) as source:
        image = source.convert("RGB")
    x = T.ToTensor()(T.Resize((128, 128))(image)).unsqueeze(0)

    # 구조 비교 전용 순전파에서 불필요한 연산 그래프 생성 방지
    with torch.no_grad():
        # 공통 입력 특징 맵([1, 8, 128, 128]) 생성
        h = nn.Conv2d(in_channels=3, out_channels=8, kernel_size=3, padding=1)(x).relu()

        # 공간 크기(128×128)에 의존하는 단순 평탄화 분류기 (입력 폭 131,072)
        flat = nn.Sequential(nn.Flatten(), nn.Linear(8 * 128 * 128, 10))
        # 공간 축을 1×1로 요약해 해상도 독립성을 확보한 GAP 분류기 (입력 폭 8)
        gap = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, 10))

        for layer in (flat, gap):
            # 각 파라미터 텐서의 원소 수(numel)를 합산해 총 학습 파라미터 규모 산출
            count = sum(p.numel() for p in layer.parameters())
            print(count, layer(h).shape)
            assert count == (1310730 if layer is flat else 90)

        # 해상도 변화 대응력 확인을 위해 특징 맵의 공간 크기만 224×224로 확대
        large = nn.functional.interpolate(h, size=(224, 224))
        assert gap(large).shape == (1, 10)

        # 평탄화 분류기의 고정 입력 폭(131,072) 초과로 인한 런타임 오류 의도적 재현
        try:
            flat(large)
        except RuntimeError as exc:
            print("예상한 직결 실패", str(exc).splitlines()[0])
        else:
            # 예외 미발생 시 해상도 의존성 검증 실패로 간주해 즉시 중단
            raise AssertionError("원래 해상도와 비교하세요.")


if __name__ == "__main__":
    # 커맨드라인 실행 인자 전달용 표준 모듈
    # - sys : 스크립트 실행 시 전달된 외부 인자(argv) 참조
    import sys

    # 실습 실행 진입점 모듈
    # - main : s03 실습 ID와 CLI 인자를 받아 전체 파이프라인 실행
    from vision import main

    main(["s03", *sys.argv[1:]])

"""
설계 평가:
동일 특징 맵에 flat·gap 두 헤드를 병렬 비교해 파라미터 효율(1,310,730 vs 90)과
해상도 불변성 차이를 수치와 예외로 명확히 입증. no_grad 및 리소스 자동 해제를 적용해
검증 코드의 안전성과 실행 효율 확보.
"""
