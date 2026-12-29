import sys
 
from PIL import Image
 
from page_reader import MODES, read_image
 
USAGE = (
    "Использование: python src/cli.py путь_к_фото.jpg [--mode word|line|page]\n"
    "  word: одно слово (по умолчанию), line: строка, page: страница из нескольких строк"
)
 
 
def parse_args(argv):
    args = list(argv)
    mode = "word"
    if "--mode" in args:
        i = args.index("--mode")
        if i + 1 >= len(args) or args[i + 1] not in MODES:
            print(USAGE)
            sys.exit(1)
        mode = args[i + 1]
        del args[i:i + 2]
    if not args:
        print(USAGE)
        sys.exit(1)
    return args[0], mode
 
 
def main():
    path, mode = parse_args(sys.argv[1:])
    try:
        image = Image.open(path)
    except (FileNotFoundError, Image.UnidentifiedImageError):
        print(f"Не удалось открыть изображение: {path}")
        sys.exit(1)
 
    try:
        print(read_image(image, mode))
    except FileNotFoundError as error:
        print(error)
        sys.exit(1)
 
 
if __name__ == "__main__":
    main()
 
