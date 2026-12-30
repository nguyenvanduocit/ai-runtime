set positional-arguments

default:
    @just --list

doctor:
    python3 air doctor

setup model="all":
    python3 -m tools.dev setup "$1"

build model="all":
    python3 -m tools.dev build "$1"

test model="all":
    python3 -m tools.dev test "$1"

verify model="all":
    python3 -m tools.dev verify "$1"

lint model="all":
    python3 -m tools.dev lint "$1"

clean model="all":
    python3 -m tools.dev clean "$1"

bench model="all" *args:
    python3 air bench "$@"

run model *args:
    python3 air run "$@"

serve model="all" *args:
    python3 air serve "$@"
