# PyTorch 옵티마이저 및 자동 미분 제어 모듈
# - torch : 본체·분류기 차등 학습률을 적용한 AdamW 옵티마이저 생성 용도
import torch

# 신경망 계층 모듈
# - nn : 사전학습 모델 계층 제어 인터페이스 유지 (실습 템플릿 호환)
from torch import nn

"""
사전학습 ResNet18의 미세조정 범위(last·all)에 따라 기울기 추적과 정규화 통계를 선택적으로
개방하고, 기존 본체와 새 분류기에 차등 학습률을 적용한 뒤 첫 갱신 변화량으로 동결 무결성 검증.
"""


def open_blocks(net, mode):
    """미세조정 모드(last·all)에 맞춰 layer4 또는 전체 본체의 기울기 추적 활성화."""
    if mode == "last":
        # 상위 의미 특징만 적응시키고 저수준 표현은 보존하기 위해 layer4만 개방 (fc는 기존 개방 유지)
        net.layer4.requires_grad_(True)
    elif mode == "all":
        # 도메인 전반의 표현 재조정을 위해 모델 전체 파라미터 개방
        net.requires_grad_(True)
    else:
        # 잘못된 모드 전달 시 동결 상태가 조용히 유지되는 오류 방지
        raise ValueError(f"지원하지 않는 mode: {mode}")


def set_training(net, mode):
    """검증 직후 eval로 전환된 상태에서 미세조정 범위의 BatchNorm 통계만 훈련 모드로 복원."""
    # 매 에폭 검증 종료 시 전체가 eval이므로 기준 상태를 먼저 고정
    net.eval()
    net.fc.train()

    if mode == "last":
        # 동결 구간의 running_mean·running_var 오염을 막고 layer4 통계만 갱신
        net.layer4.train()
    elif mode == "all":
        # 전체 미세조정 시 모든 BatchNorm 통계 갱신 허용
        net.train()
    else:
        # 유효하지 않은 모드 입력을 조기에 차단
        raise ValueError(f"지원하지 않는 mode: {mode}")


def fine_optimizer(net):
    """개방된 본체 파라미터와 새 분류기(fc)에 1:10 차등 학습률을 적용한 AdamW 생성."""
    body = [
        p
        for n, p in net.named_parameters()
        if p.requires_grad and not n.startswith("fc.")
    ]
    # 사전학습 가중치 급변(catastrophic forgetting) 방지를 위해 본체 학습률을 분류기의 1/10로 제한
    groups = [{"params": body, "lr": 1e-4}, {"params": net.fc.parameters(), "lr": 1e-3}]
    return torch.optim.AdamW(groups)


def audit_update(diff, mode):
    """첫 가중치 갱신 변화량을 검사해 동결 구간 미갱신 및 개방 구간 실제 갱신 보장."""
    if mode == "last":
        # 부분 미세조정 시 초반 특징 추출기(conv1) 가중치 불변 확인
        assert diff["conv1"] == 0, diff
    elif mode == "all":
        # 전체 미세조정 시 초반 계층(conv1)까지 정상 갱신 확인
        assert diff["conv1"] > 0, diff
    else:
        # 미지원 모드에서 conv1 검증이 누락되는 문제 차단
        raise ValueError(f"지원하지 않는 mode: {mode}")

    # 두 모드 공통으로 개방된 상위 블록과 분류기의 실제 갱신 여부 검증
    assert diff["layer4"] > 0 and diff["fc"] > 0, diff


if __name__ == "__main__":
    # 커맨드라인 실행 인자 전달용 표준 모듈
    # - sys : 스크립트 실행 시 전달된 외부 인자(argv) 참조
    import sys

    # 실습 실행 진입점 모듈
    # - main : last 미세조정 파이프라인 ID와 CLI 인자를 받아 학습 실행
    from vision import main

    main(["last", *sys.argv[1:]])

"""
설계 평가:
개방 범위(open_blocks)·정규화 모드(set_training)·차등 학습률(fine_optimizer)·갱신 감사(audit_update)로
미세조정 절차를 단계별 분리해 책임 명확화. 잘못된 mode 조기 예외 처리와 assert 진단 정보로
부분 동결 누락 위험을 최소화.
"""
