set positional-arguments

default:
    @just --list

doctor:
    python3 air doctor

setup model="all":
    python3 -m tools.dev setup "$1"

build model="all" *args:
    python3 -m tools.dev build "$@"

test model="all" *args:
    python3 -m tools.dev test "$@"

verify model="all" *args:
    python3 -m tools.dev verify "$@"

lint model="all" *args:
    python3 -m tools.dev lint "$@"

clean model="all":
    python3 -m tools.dev clean "$1"

bench model="all" *args:
    python3 air bench "$@"

run model *args:
    python3 air run "$@"

serve model="all" *args:
    python3 air serve "$@"
