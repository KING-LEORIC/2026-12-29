# PyTorch 텐서 연산 및 활성화·추론 제어 모듈
# - torch : 잔차 결합 후 ReLU 적용 및 검증 시 기울기 추적 비활성화(no_grad) 용도
import torch

# 이미지 파일 로드 및 색공간 변환 모듈
# - Image : 원본 이미지를 열고 3채널 RGB로 통일하기 위한 용도
from PIL import Image

# 신경망 계층 및 모델 기반 클래스 모듈
# - nn : 합성곱·배치정규화·풀링·선형 계층 조합 및 커스텀 Residual 블록 정의 용도
from torch import nn

# 이미지 전처리 변환 유틸리티
# - T : 해상도별 리사이즈 및 텐서 변환 수행
from torchvision import transforms as T

"""
잔차 블록(Residual)과 전역 평균 풀링(GAP) 헤드를 결합한 3단계 CNN 모델을 직접 설계하고,
두 입력 해상도(128, 224)에서의 특징 맵 축소 흐름·최종 출력 규격·블록 가중치 독립성 검증.
"""


def head(channels, k):
    """입력 해상도와 무관하게 채널 수(channels)를 k개 클래스 점수로 매핑하는 GAP 분류 헤드 생성."""
    # 공간 축을 1×1로 평균 요약하고 배치 축(0번)만 보존해 해상도 독립적 선형 분류 수행
    return nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(1), nn.Linear(channels, k))


def conv_bn(a, b):
    """채널 변환과 학습 안정화를 위해 3×3 합성곱과 배치 정규화를 결합한 기본 블록 생성."""
    # 직후 BatchNorm에 편향 역할이 중복되므로 합성곱 편향(bias=False) 제거
    return nn.Sequential(
        nn.Conv2d(in_channels=a, out_channels=b, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(b),
    )


def count_params(model):
    """모델 내 전체 파라미터 텐서의 원소 수를 합산해 총 파라미터 규모 반환."""
    return sum(p.numel() for p in model.parameters())


class Residual(nn.Module):
    """입력 텐서와 동일한 크기의 잔차 변환 경로를 우회 결합(skip connection)하는 블록."""

    def __init__(self, c):
        """채널 수(c)와 공간 크기를 유지하는 두 단계 conv_bn 잔차 변환 경로 등록."""
        super().__init__()
        # 덧셈 결합 시 형태 일치를 보장하기 위해 풀링 없이 채널·크기를 유지하는 경로 구성
        self.f = nn.Sequential(conv_bn(c, c), nn.ReLU(), conv_bn(c, c))

    def forward(self, x):
        """잔차 변환 결과와 원본 입력을 더해 비선형 활성화(ReLU) 후 반환."""
        update = self.f(x)
        # 브로드캐스팅이나 형태 불일치로 인한 오동작 방지를 위한 덧셈 직전 모양 검증
        assert x.shape == update.shape, (x.shape, update.shape)
        return torch.relu(x + update)


def advanced(k):
    """채널 확장(32→64→128)과 공간 축소(1/2)를 3회 반복한 독립 잔차 블록 기반 CNN 생성."""
    layers = []
    a = 3
    for b in (32, 64, 128):
        # 가중치 공유 방지를 위해 반복마다 신규 Residual(b) 인스턴스를 생성해 추가
        layers.extend([conv_bn(a, b), nn.ReLU(), nn.MaxPool2d(2), Residual(b)])
        a = b
    return nn.Sequential(*layers, head(128, k))


build = advanced

EXPECTED = 482730


# 구조·해상도 검증 구간에서 불필요한 연산 그래프 생성 및 메모리 낭비 차단
@torch.no_grad()
def run(path):
    """설계된 CNN의 총 파라미터 수, 해상도별 계층 통과 형태, 잔차 블록 독립성 검증."""
    net = build(10).eval()
    count = count_params(net)
    print(net, "파라미터", count)
    assert count == EXPECTED, (count, EXPECTED)

    # 반복문 내 중복 디스크 I/O 방지를 위해 원본 이미지를 한 번만 열어 RGB로 통일
    with Image.open(path) as source:
        image = source.convert("RGB")

    # 서로 다른 해상도(128, 224)에서도 동일한 최종 출력([1, 10])과 1/2·1/4·1/8 축소 확인
    for side in (128, 224):
        x = T.ToTensor()(T.Resize((side, side))(image)).unsqueeze(0)
        spatial = []
        for j, layer in enumerate(net):
            before = x.shape
            x = layer(x)
            print(j, layer.__class__.__name__, tuple(before), "→", tuple(x.shape))
            if x.ndim == 4 and before[-1] != x.shape[-1]:
                spatial.append(x.shape[-1])
        assert x.shape == (1, 10)
        assert spatial == [side // 2, side // 4, side // 8]

    # 객체 ID 중복 여부로 세 잔차 블록의 독립 인스턴스 생성 보장
    blocks = [m for m in net if isinstance(m, Residual)]
    assert len(blocks) == len({id(b) for b in blocks}) == 3

    # 동일 인스턴스 재사용(공유) 대비 독립 인스턴스 적층 시 파라미터 수 3배 증가 검증
    one = Residual(32)
    shared = nn.Sequential(one, one, one)
    distinct = nn.Sequential(*[Residual(32) for _ in range(3)])
    print("같은 폭 32에서 공유 / 독립", count_params(shared), count_params(distinct))
    assert count_params(distinct) == 3 * count_params(shared)


if __name__ == "__main__":
    # 커맨드라인 실행 인자 전달용 표준 모듈
    # - sys : 스크립트 실행 시 전달된 외부 인자(argv) 참조
    import sys

    # 실습 실행 진입점 모듈
    # - main : s04 실습 ID와 CLI 인자를 받아 전체 파이프라인 실행
    from vision import main

    main(["s04", *sys.argv[1:]])

"""
설계 평가:
Residual 블록과 conv_bn·head 헬퍼로 계층 책임을 분리해 구조 가독성과 재사용성 확보.
파라미터 집계 함수 통일 및 이미지 단일 로드로 중복 로직과 I/O를 줄이고,
두 해상도·가중치 독립성 검증으로 모델 설계의 구조적 무결성 보장.
"""
