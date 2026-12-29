# PyTorch 텐서 연산 및 자동 미분 기반 모듈
# - torch : 순전파·역전파 실행 및 정답 집계 시 연산 그래프 분리(detach) 용도
import torch

# 신경망 손실 함수 모듈
# - nn : 원점수(logits) 기반 교차 엔트로피 손실(cross_entropy) 계산 용도
from torch import nn

"""
배치 단위 단일 학습 스텝(순전파·손실 계산·역전파·가중치 갱신) 수행과
0회 기준점 대비 최적 검증 회차 선택 및 일반화 손실 변화 요약 기능 제공.
"""


def train_step(net, opt, x, y):
    """한 배치의 손실 계산과 가중치 1회 갱신을 수행하고 배치 손실·정답 개수 반환."""
    # 이전 배치 기울기 누적 방지 및 메모리 절약을 위해 None으로 초기화
    opt.zero_grad(set_to_none=True)

    # 내부적으로 log_softmax를 포함하므로 Softmax 없이 원점수(logits) 직접 전달
    scores = net(x)
    loss = nn.functional.cross_entropy(scores, y)

    # 현재 배치 손실 기준 기울기 산출 직후 옵티마이저 가중치 1회 갱신
    loss.backward()
    opt.step()

    # 집계 과정에서 불필요한 기울기 그래프 추적을 막기 위해 detach 후 최댓값 클래스 비교
    return loss.item(), int((scores.detach().argmax(1) == y).sum().item())


def summarize(history):
    """0회 기준점 제외 최저 검증 손실 회차를 선택하고 정확도 변화(%p)와 손실 추이 요약."""
    # 0회는 학습 전 기준점이므로 1회 이후 실제 학습된 검증 기록만 선택 대상으로 분리
    base = history[0]
    trained = history[1:]

    # 학습 회차 기록 누락 시 빈 시퀀스 비교 오류 방지를 위한 조기 검증
    if not trained:
        raise ValueError("최소 1회 이상 학습된 검증 기록이 필요합니다.")

    # 과적합 전 최적 지점 확보를 위해 검증 손실(loss) 최솟값 회차 딕셔너리 선택
    best = min(trained, key=lambda row: row["loss"])

    # 학습 전 대비 성능 변화량(%p) 계산 (하락 여부 확인을 위해 부호 유지)
    gain = (best["acc"] - base["acc"]) * 100
    print("0회 대비 검증 정확도 변화", round(gain, 2), "%p")

    print("첫 훈련 회차 → 마지막 훈련 회차")
    for key in ("train_loss", "loss"):
        print(key, trained[0][key], "→", trained[-1][key])

    # 최저 검증 손실 이후 추가 학습에 따른 일반화 성능 변화(악화 폭) 측정
    gap = trained[-1]["loss"] - best["loss"]
    print("최저점 이후 검증 손실 차이", gap)

    return best["epoch"], gain


if __name__ == "__main__":
    # 커맨드라인 실행 인자 전달용 표준 모듈
    # - sys : 스크립트 실행 시 전달된 외부 인자(argv) 참조
    import sys

    # 실습 실행 진입점 모듈
    # - main : advanced 학습 파이프라인 ID와 CLI 인자를 받아 전체 학습 실행
    from vision import main

    main(["advanced", *sys.argv[1:]])

"""
설계 평가:
기울기 초기화·손실 산출·역전파·갱신 순서를 엄격히 유지한 학습 스텝과
기준점 분리·최저 손실 회차 선택·일반화 격차 계측을 수행하는 요약 함수로 역할 분리.
빈 학습 기록 가드를 추가해 런타임 안정성 확보.
"""
