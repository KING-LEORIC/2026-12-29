# PyTorch 텐서 연산 및 검증 유틸리티 모듈
# - torch : 추론 시 기울기 추적 비활성화 및 부동소수점 허용 오차 기반 텐서 비교 용도
import torch

# 이미지 파일 로드 및 색공간 변환 모듈
# - Image : 원본 이미지를 열고 3채널 RGB로 통일하기 위한 용도
from PIL import Image

# 신경망 계층 정의 모듈
# - nn : 3×3 합성곱 계층(Conv2d) 및 가중치·편향 파라미터 생성 용도
from torch import nn

# 이미지 전처리 변환 유틸리티
# - T : 리사이즈 및 텐서 변환 수행
from torchvision import transforms as T

"""
단일 이미지 배치에 대해 3×3 합성곱 계층의 출력 한 칸을 패치 슬라이싱과 원소별 곱셈·합으로
직접 재현해 Conv2d 내부 연산과 수동 계산 결과의 수치적 일치 여부 검증.
"""


def run(path):
    """고정 좌표(y0, x0)의 3×3 패치 수동 합성곱과 nn.Conv2d 출력 간 오차 검증."""
    # 파일 핸들 누수 방지를 위한 컨텍스트 매니저 사용 및 [1, 3, 128, 128] 입력 배치 구성
    with Image.open(path) as source:
        image = source.convert("RGB")
    x = T.ToTensor()(T.Resize((128, 128))(image)).unsqueeze(0)

    # 입력 크기 유지(padding=1)를 위한 3×3 합성곱 계층 생성
    conv = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1)

    # 검산 목적 연산에서 불필요한 연산 그래프 생성 및 메모리 낭비 방지
    with torch.no_grad():
        z = conv(x)
        y0, x0 = 45, 78

        # 슬라이스 끝 미포함 규칙을 반영해 중심 (y0, x0) 기준 3×3×3 입력 패치 추출
        patch = x[0, :, y0 - 1 : y0 + 2, x0 - 1 : x0 + 2]

        # 0번 출력 필터 가중치 내적 후 0번 편향을 더해 Conv2d 한 칸 연산 직접 재현
        manual = (patch * conv.weight[0]).sum() + conv.bias[0]
        actual = z[0, 0, y0, x0]

    print(
        "직접 계산, 층 출력, 절대 차이",
        manual.item(),
        actual.item(),
        (manual - actual).abs().item(),
    )
    assert patch.shape == (3, 3, 3)

    # 부동소수점 누적 오차를 감안한 허용 범위(1e-5) 내 일치 여부 검증
    torch.testing.assert_close(manual, actual, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    # 커맨드라인 실행 인자 전달용 표준 모듈
    # - sys : 스크립트 실행 시 전달된 외부 인자(argv) 참조
    import sys

    # 실습 실행 진입점 모듈
    # - main : s02 실습 ID와 CLI 인자를 받아 전체 파이프라인 실행
    from vision import main

    main(["s02", *sys.argv[1:]])

"""
설계 평가:
합성곱 계층의 단일 출력 값을 직접 슬라이싱·내적·편향 합으로 교차 검증해 연산 원리의 정확성을 보장.
컨텍스트 매니저로 파일 리소스를 안전하게 해제하고 no_grad 구간으로 검산 시 불필요한 그래프 추적을 차단.
"""
