## Generate `requirements.txt` Without Versions (Exclude pip, setuptools, and wheel)

```bash
python -m pip list --format=freeze --exclude pip --exclude setuptools --exclude wheel | cut -d '=' -f 1 > requirements.txt
```