# Tests

이 폴더는 최소 회귀 테스트와 스모크 테스트를 담습니다.

## 현재 테스트 범위

- 시나리오 파일이 정상 로드되는지
- Gym 환경이 reset/step 되는지
- 요청된 상태 필드가 실제로 노출되는지

## 실행

```bash
./.venv/bin/python -m pytest
```

