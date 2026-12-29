# PyTorch 텐서 연산·난수 상태 분리·허용 오차 검증 모듈
# - torch : 잔차 결합 활성화, 난수 시드 격리(fork_rng), 기울기 검증 및 테스트 텐서 생성 용도
import torch

# 신경망 계층 및 모델 기반 클래스 모듈
# - nn : 합성곱·배치정규화·풀링·선형 계층 구성 및 Residual 커스텀 모듈 정의 용도
from torch import nn

"""
너비(WIDTH=16 또는 24) 선택이 가능한 2-블록 잔차 CNN(MyCNN_v4) 정의 및
CPU 기반 모양·잔차 덧셈·기울기 흐름 사전 검산 기능 제공.
"""

WIDTH = 16
ARCHITECTURE = "MyCNN_v4"
BLOCKS = 2


class Residual(nn.Module):
    """공간 크기와 채널 수를 유지한 채 수정량(delta)을 우회 결합하는 잔차 블록."""

    def __init__(self, c):
        """음수 수정량 보존을 위해 마지막 ReLU를 제외한 두 단계 합성곱·정규화 경로 구성."""
        super().__init__()
        # 덧셈 전 수정량 부호(양·음) 손실 방지를 위해 마지막 BatchNorm 뒤 ReLU 제외
        self.main = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(),
            nn.Conv2d(c, c, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c),
        )

    def forward(self, x):
        """원본 입력을 보존한 채 수정량을 더해 비선형 활성화(ReLU) 후 반환."""
        delta = self.main(x)
        # 브로드캐스팅 오동작 방지를 위한 덧셈 직전 텐서 모양 일치 검증
        assert x.shape == delta.shape, (x.shape, delta.shape)
        return torch.relu(x + delta)


def transition(c):
    """채널 수를 2배로 확장하고 공간 해상도를 절반으로 축소하는 전환 계층 리스트 반환."""
    # Sequential 중첩으로 인한 층 인덱스 어긋남 방지를 위해 평면 리스트로 반환
    return [
        nn.Conv2d(c, 2 * c, kernel_size=3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(2 * c),
        nn.ReLU(),
    ]


def build(k=10, width=None):
    """선택 너비 또는 복원 시 저장 너비(width)로 동일한 15계층 MyCNN_v4 모델 생성."""
    w = WIDTH if width is None else width
    # 허용 범위 외 너비 및 bool 타입 혼입 차단을 위한 엄격한 정수 타입 검사
    if type(w) is not int or w not in (16, 24):
        raise ValueError("my_cnn.py의 WIDTH에는 정수 16 또는 24를 입력하세요.")
    if type(k) is not int or k < 2:
        raise ValueError("분류할 종류 수 k는 2 이상의 정수여야 합니다.")

    layers = []
    # 초기 해상도를 빠르게 1/4로 축소해 후속 잔차 블록 연산 비용 절감
    layers.extend(
        [
            nn.Conv2d(3, w, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(w),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        ]
    )

    # 단일 모듈(append)과 층 리스트(extend)를 구분해 총 15계층 평면 구조 유지
    layers.append(Residual(w))
    layers.extend(transition(w))
    layers.append(Residual(2 * w))
    layers.extend(transition(2 * w))

    # 해상도 독립성과 cross_entropy 호환성 확보를 위해 GAP 후 Softmax 미적용 원점수 출력
    layers.extend([nn.AdaptiveAvgPool2d(1), nn.Flatten(1), nn.Linear(4 * w, k)])
    return nn.Sequential(*layers)


def _check_add(block):
    """배치 정규화 스케일 고정 후 음수 수정량 보존 및 ReLU 절단 동작 검증."""
    block.eval()
    x = torch.full((1, 1, 2, 2), 3.0)
    with torch.no_grad():
        block.main[-1].weight.zero_()
        for change, target in [(-1.0, 2.0), (-5.0, 0.0)]:
            block.main[-1].bias.fill_(change)
            torch.testing.assert_close(
                block(x.clone()),
                torch.full_like(x, target),
                msg="수정량의 부호와 ReLU를 적용하는 순서를 확인하세요.",
            )


def design():
    """외부 데이터·가중치 없이 CPU에서 파라미터 수, 모양, 잔차 덧셈, 기울기 흐름 검산."""
    # 본 학습의 난수 시퀀스 오염 방지를 위해 검산용 RNG 상태 격리
    with torch.random.fork_rng(devices=[]), torch.enable_grad():
        torch.random.default_generator.manual_seed(42)
        w, k = WIDTH, 10
        model = build(k)
        if len(model) != 15 or not all(isinstance(model[i], Residual) for i in (4, 8)):
            raise ValueError(
                "입구 4개 층과 두 잔차 블록의 위치, 전환 층의 추가 방법을 확인하세요."
            )
        _check_add(Residual(1))
        count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        expected = 180 * w**2 + (53 + 4 * k) * w + k
        if count != expected:
            raise ValueError(
                f"학습 파라미터 {count:,}개 · 예상 {expected:,}개. 합성곱 편향과 채널 수를 확인하세요."
            )
        print(
            ARCHITECTURE, "폭", w, "잔차 블록", BLOCKS, "학습 파라미터", f"{count:,}개"
        )
        # 배치 축 고정·누락 오류 검출을 위해 서로 다른 배치 크기(2, 1)와 해상도(128, 224) 교차 검증
        for batch, side in ((2, 128), (1, 224)):
            z = torch.randn(batch, 3, side, side)
            print("입력", tuple(z.shape))
            expected_shape = {
                0: (batch, w, side // 2, side // 2),
                3: (batch, w, side // 4, side // 4),
                4: (batch, w, side // 4, side // 4),
                7: (batch, 2 * w, side // 8, side // 8),
                8: (batch, 2 * w, side // 8, side // 8),
                11: (batch, 4 * w, side // 16, side // 16),
                13: (batch, 4 * w),
                14: (batch, k),
            }
            model.zero_grad(set_to_none=True)
            for i, layer in enumerate(model):
                z = layer(z)
                if i in expected_shape:
                    if tuple(z.shape) != expected_shape[i]:
                        raise ValueError(
                            f"{i}번 층의 출력 {tuple(z.shape)} · 예상 {expected_shape[i]}"
                        )
                    if i in (4, 8, 11, 14):
                        print(" ", i, layer.__class__.__name__, tuple(z.shape))
            loss = nn.functional.cross_entropy(z, torch.arange(batch))
            loss.backward()
            for name, param in model.named_parameters():
                if param.grad is None or not torch.isfinite(param.grad).all():
                    raise ValueError(
                        f"{name}의 기울기 누락 또는 비정상 값. 층 연결을 확인하세요."
                    )
            for i in (4, 8):
                if not model[i].main[0].weight.grad.abs().sum().item():
                    raise ValueError(
                        f"{i}번 잔차 블록의 수정 경로에 기울기가 전달되지 않았습니다."
                    )
        print("두 입력 크기 · 잔차 덧셈 · 기울기 검사 통과")
        return count


if __name__ == "__main__":
    # 실습 실행 진입점 모듈
    # - main : design 검산 모드로 모델 구조 검증 실행
    from vision import main

    main(["design"])

"""
설계 평가:
입구 다운샘플링·독립 잔차 블록·전환 계층·GAP 헤드를 15계층 평면 Sequential로 조합해
인덱스 기반 구조 검증과 체크포인트 복원 호환성 확보. fork_rng 격리, 엄격한 타입 검사,
잔차 부호 보존 테스트를 통해 학습 전 설계 결함을 조기에 차단.
"""
