"""API 키 읽기. 키는 코드에 적지 않는다.

읽는 순서
  1) 이미 설정된 환경 변수
  2) 저장소 맨 위의 .env 파일 (.env.example을 복사해 값을 채운 것, git에 올리지 않음)
  3) 코랩 보안 비밀(왼쪽 열쇠 아이콘, "노트북 액세스" 켜기)
"""
import os

from .paths import ROOT

NAMES = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "EXAONE_API_KEY")


def _from_dotenv():
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k in NAMES and v and not os.environ.get(k):
            os.environ[k] = v


def _from_colab():
    try:
        from google.colab import userdata  # 코랩에서만 있음
    except ImportError:
        return
    for k in NAMES:
        if os.environ.get(k):
            continue
        try:
            v = userdata.get(k)
        except Exception:
            v = None
        if v:
            os.environ[k] = v


def load_keys(required=()):
    """키를 환경 변수로 올린다. required에 든 키가 없으면 멈춘다. 키 값은 출력하지 않는다."""
    _from_dotenv()
    _from_colab()
    missing = [k for k in required if not os.environ.get(k)]
    if missing:
        raise SystemExit(f"키가 없습니다: {', '.join(missing)} (.env 또는 코랩 보안 비밀에 넣어 주세요)")
    return {k: bool(os.environ.get(k)) for k in NAMES}
