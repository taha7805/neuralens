# Contributing to NeuraLens

Thank you for your interest in contributing! Here's how to get started.

## Development Setup

```bash
git clone https://github.com/yourusername/neuralens.git
cd neuralens
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Running Tests

```bash
pytest tests/ -v
```

All new features must include corresponding tests in `tests/`.

## Commit Convention

We follow [Conventional Commits](https://www.conventionalcommits.org/):

| Prefix | When to use |
|--------|-------------|
| `feat:` | New feature |
| `fix:` | Bug fix |
| `docs:` | Documentation only |
| `test:` | Adding or updating tests |
| `refactor:` | Code change, no feature/fix |
| `chore:` | Build, tooling, config |

## Pull Request Checklist

- [ ] Tests pass (`pytest tests/ -v`)
- [ ] No `*.pkl` or model files committed
- [ ] CRLF line endings not introduced (`.gitattributes` handles this)
- [ ] Docstrings on new public methods
- [ ] README updated if a feature was added or changed

## Reporting Issues

Please include:
- Python version
- OS
- Steps to reproduce
- Full traceback (if applicable)
