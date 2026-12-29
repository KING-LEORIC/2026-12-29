# PyTorch 텐서 연산 및 동등성·허용 오차 검증 모듈
# - torch : 예측 인덱스 일치 비교(equal) 및 원점수 허용 오차 검증(assert_close) 용도
import torch

# 신경망 계층 모듈
# - nn : 실습 공통 임포트 인터페이스 유지 (템플릿 호환)
from torch import nn

"""
복원 모델의 검증 예측 재현성을 시험 전 사전 대조하고, 혼동행렬 기반 정답 수·정밀도·재현율
산출과 검증 지표(Macro F1 내림차순·손실 오름차순) 기준 최종 모델 채택 기능 제공.
"""


def check_reload(z, saved):
    """복원 모델의 재계산 점수와 저장된 검증 점수의 예측 일치 및 수치 허용 오차 검증."""
    # 시험 평가 진입 전 클래스 순서·전처리 불일치 검출을 위한 행별 최댓값 인덱스 비교
    same = torch.equal(z.argmax(dim=1), saved.argmax(dim=1))
    if not same:
        raise ValueError("검증 예측 불일치. 클래스 순서와 입력 변환을 확인하세요.")

    # CPU/GPU 연산 환경 차이에 따른 미세 오차 허용(1e-4) 및 원점수 재현 확인
    torch.testing.assert_close(z, saved, atol=1e-4, rtol=1e-4)


def analyze(cm):
    """정수 혼동행렬(행=실제, 열=예측)에서 전체 정답 수와 클래스별 정밀도·재현율 반환."""
    # 중복 호출 제거 및 일관된 참조를 위해 대각선(정답) 벡터 캐싱
    diag = cm.diagonal()
    correct = int(diag.sum().item())

    # 예측·실제 표본이 없는 클래스의 0 나누기(NaN/Inf) 방지를 위한 최소 분모(1) 보장
    precision = diag / cm.sum(0).clamp_min(1)
    recall = diag / cm.sum(1).clamp_min(1)

    return correct, precision, recall


def pick(rows):
    """시험 점수 배제 상태에서 검증 Macro F1 최대, 동점 시 검증 손실 최소 후보 반환."""
    # 빈 후보 목록 전달 시 불명확한 인덱스 오류 방지를 위한 조기 검증
    if not rows:
        raise ValueError("비교할 검증 후보가 없습니다.")

    # 전체 정렬(O(n log n)) 대신 단일 순회(O(n)) min 사용, 동점 시 입력 선순위 자동 유지
    return min(rows, key=lambda r: (-r["val_f1"], r["val_loss"]))


if __name__ == "__main__":
    # 커맨드라인 실행 인자 전달용 표준 모듈
    # - sys : 스크립트 실행 시 전달된 외부 인자(argv) 참조
    import sys

    # 실습 실행 진입점 모듈
    # - main : 검증 비교표 생성(compare) 모드로 평가 파이프라인 실행
    from vision import main

    main(["compare", *sys.argv[1:]])

"""
설계 평가:
복원 무결성 확인(check_reload)·지표 집계(analyze)·후보 채택(pick)을 세 함수로 분리해
시험 데이터 누출 없이 검증 기준 모델 선택 절차 확립. 대각선 캐싱, 0 나누기 방어, O(n)
최솟값 탐색과 빈 입력 가드로 안전성 및 간결성 확보.
"""
