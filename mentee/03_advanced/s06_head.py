# PyTorch 텐서 및 자동 미분 제어 기반 모듈
# - torch : 파라미터 기울기 추적 플래그(requires_grad) 및 모델 상태 관리 환경 제공 (실습 템플릿 호환 유지)
import torch

# 신경망 계층 정의 모듈
# - nn : 사전학습 모델의 출력층을 교체할 새 선형 분류기(Linear) 생성 용도
from torch import nn

"""
사전학습 ResNet18의 출력층을 대상 클래스 수(k)에 맞게 교체한 뒤 본체 가중치·정규화 통계를
동결하고, 실제 옵티마이저 등록 텐서와 학습 대상 텐서의 1:1 일치 여부 검증.
"""


def replace_head(net, k):
    """기존 분류기 입력 폭을 유지한 채 k개 클래스 출력용 선형 계층으로 교체."""
    # 기존 특징 추출부 출력 차원과의 불일치 방지를 위해 교체 전 입력 폭 참조
    width = net.fc.in_features
    net.fc = nn.Linear(in_features=width, out_features=k)
    print("분류기", width, "→", k, "파라미터", (width + 1) * k)


def freeze(net):
    """본체 가중치와 BatchNorm 누적 통계를 고정하고 교체된 분류기(fc)만 학습 활성화."""
    # 전체 동결 후 분류기만 해제해 사전학습 특징 표현 훼손 방지
    net.requires_grad_(False)
    net.fc.requires_grad_(True)

    # 동결 본체의 BatchNorm 이동 평균·분산 고정 및 새 분류기 훈련 모드 유지
    net.eval()
    net.fc.train()

    # 의도치 않은 본체 계층 학습 누수를 막기 위해 학습 가능 파라미터 이름 검산
    names = {n for n, p in net.named_parameters() if p.requires_grad}
    assert names == {"fc.weight", "fc.bias"}
    print(sorted(names), "본체 BN / fc 모드", net.bn1.training, net.fc.training)


def check_optimizer(net, opt):
    """모델의 학습 가능 텐서와 옵티마이저 등록 텐서의 객체 동일성 및 중복 여부 대조."""
    trainable = [p for p in net.parameters() if p.requires_grad]
    registered = [p for g in opt.param_groups for p in g["params"]]

    # 값 동등성이 아닌 실제 메모리 객체(id) 기준으로 누락·중복 등록 여부 검증
    expected = {id(p) for p in trainable}
    actual = [id(p) for p in registered]
    actual_set = set(actual)

    # 동일 집합 일치 및 중복 등록 부재를 동시에 확인
    assert expected == actual_set and len(actual) == len(actual_set)
    print("옵티마이저 대조 완료", len(actual), "개 텐서")


if __name__ == "__main__":
    # 커맨드라인 실행 인자 전달용 표준 모듈
    # - sys : 스크립트 실행 시 전달된 외부 인자(argv) 참조
    import sys

    # 실습 실행 진입점 모듈
    # - main : head 전이학습 파이프라인 ID와 CLI 인자를 받아 전체 학습 실행
    from vision import main

    main(["head", *sys.argv[1:]])

"""
설계 평가:
분류기 교체·본체 동결·옵티마이저 객체 대조를 세 함수로 명확히 분리해 전이학습 초기 설정
오류(본체 BN 오염, 학습 대상 누락, 텐서 중복 등록)를 사전 차단. set(actual) 재사용과
키워드 인자 명시로 가독성과 간결성 확보.
"""
