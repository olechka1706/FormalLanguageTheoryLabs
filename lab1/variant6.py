"""Перебор разбиений и проверка завершимости восстановленной системы."""

import argparse
from collections import Counter, deque
from dataclasses import dataclass
from functools import cache


RULES = (
    ("121", "21"),
    ("1222033", "221122233021"),
    ("2212103", "03"),
    ("22122203033", "22202213303"),
)
FIRST_RULE = (("1", "21"), ("21",))
FIRST_SIGNATURE = {"1": 1, "21": 0}
# Сначала разбираем третье правило: его короткая правая часть
# ограничивает сигнатуру до разбора более длинных строк.
SEARCH_ORDER = (2, 1, 3)
BFS_RULES = (
    FIRST_RULE,
    (("1", "222", "0", "33"), ("221", "1", "222", "33", "0", "21")),
    (("221", "21", "03"), ("03",)),
    (("221", "222", "03", "0", "33"), ("222", "0", "221", "33", "03")),
)
BFS_SYMBOLS = {
    "1": ("rev", 1),
    "21": ("nil", 0),
    "221": ("append", 2),
    "222": ("cons", 2),
    "0": ("a", 0),
    "33": ("b", 0),
    "03": ("x", 0),
}
BFS_VARIABLES = frozenset({"a", "b", "x"})
BFS_PRECEDENCE = ("rev", "append", "cons", "nil")


@dataclass(frozen=True)
class Term:
    symbol: str
    children: tuple = ()

    def __str__(self):
        if not self.children:
            return self.symbol
        return f"{self.symbol}({', '.join(map(str, self.children))})"


def decode_bfs(codes, signature):
    """В записи по уровням дети каждого узла идут подряд в очереди."""
    nodes = []
    next_child = 1
    for index, code in enumerate(codes):
        if index >= next_child:
            raise ValueError("лишние узлы в записи терма")
        symbol, arity = signature[code]
        end = next_child + arity
        nodes.append((symbol, range(next_child, end)))
        next_child = end
    if next_child != len(nodes):
        raise ValueError("в записи терма не хватает узлов")

    terms = {}
    for index in reversed(range(len(nodes))):
        symbol, children = nodes[index]
        terms[index] = Term(symbol, tuple(terms[child] for child in children))
    return terms[0]


def encode_bfs(term, codes_by_symbol):
    queue = deque([term])
    codes = []
    while queue:
        node = queue.popleft()
        codes.append(codes_by_symbol[node.symbol])
        queue.extend(node.children)
    return "".join(codes)


def lexicographic_path_order(precedence, variables):
    """Возвращает строгое сравнение термов для заданного приоритета."""
    priority = {symbol: rank for rank, symbol in enumerate(reversed(precedence))}

    @cache
    def greater(left, right):
        if left == right or left.symbol in variables:
            return False
        if any(child == right or greater(child, right) for child in left.children):
            return True
        if right.symbol in variables:
            return False

        # При сравнении по корню левый терм должен быть больше
        # каждого аргумента правого терма.
        if not all(greater(left, child) for child in right.children):
            return False
        if left.symbol != right.symbol:
            return priority[left.symbol] > priority[right.symbol]

        for lhs_child, rhs_child in zip(left.children, right.children):
            if lhs_child != rhs_child:
                return greater(lhs_child, rhs_child)
        return False

    return greater


def check_termination():
    codes_by_symbol = {symbol: code for code, (symbol, _) in BFS_SYMBOLS.items()}
    greater = lexicographic_path_order(BFS_PRECEDENCE, BFS_VARIABLES)
    print("Приоритет: " + " > ".join(BFS_PRECEDENCE))
    certified = True
    for index, (codes, expected) in enumerate(zip(BFS_RULES, RULES), start=1):
        left, right = (decode_bfs(side, BFS_SYMBOLS) for side in codes)
        encoded = tuple(encode_bfs(term, codes_by_symbol) for term in (left, right))
        same_rule = encoded == expected
        decreases = greater(left, right)
        print(f"{index}. {left} -> {right}")
        print(f"   Кодировка: {' = '.join(encoded)} ({'совпадает' if same_rule else 'расходится'})")
        print(f"   LPO: {'убывает' if decreases else 'убывание не доказано'}")
        certified = certified and same_rule and decreases

    if certified:
        print("Все исходные правила восстановлены. Завершимость доказана.")
    return certified


def splits(word, max_code):
    """Все разбиения строки на непустые блоки заданной длины."""
    if not word:
        yield ()
        return

    for size in range(1, min(len(word), max_code) + 1):
        for tail in splits(word[size:], max_code):
            yield (word[:size], *tail)


def read_terms(word, signature, max_code, max_symbols, postfix):
    """Возвращает последовательность кодов от корня и дополненную сигнатуру."""
    if postfix:
        word = word[::-1]

    def read(position, slots, arities, tokens):
        # Каждый ещё не прочитанный узел требует хотя бы одну цифру.
        if slots > len(word) - position:
            return
        if slots == 0:
            if position == len(word):
                yield tokens, arities
            return

        for size in range(1, min(max_code, len(word) - position) + 1):
            code = word[position:position + size]
            if postfix:
                code = code[::-1]

            if code in arities:
                yield from read(
                    position + size, slots - 1 + arities[code],
                    arities, (*tokens, code),
                )
                continue

            if len(arities) == max_symbols:
                continue

            for arity in range(4):
                if arity == 2 and list(arities.values()).count(2) >= 2:
                    continue
                yield from read(
                    position + size, slots - 1 + arity,
                    {**arities, code: arity}, (*tokens, code),
                )

    yield from read(0, 1, signature, ())


def candidates(max_code, max_symbols, postfix):
    # В постфиксной записи фиксированный терм [1]([21]) даёт 211.
    if postfix or max_code < 2 or max_symbols < len(FIRST_SIGNATURE):
        return

    def search(remaining, signature, parsed_rules, forbidden_variables):
        if not remaining:
            variables = {
                code for code, arity in signature.items()
                if arity == 0 and code not in forbidden_variables
            }
            if list(signature.values()).count(2) == 2 and variables:
                yield signature, tuple(parsed_rules[i] for i in range(len(RULES))), variables
            return

        index, *rest = remaining
        left, right = RULES[index]
        for rhs, rhs_signature in read_terms(
            right, signature, max_code, max_symbols, postfix,
        ):
            for lhs, arities in read_terms(
                left, rhs_signature, max_code, max_symbols, postfix,
            ):
                # Переменная не может быть корнем левой части или впервые
                # появляться справа. Остальные листья могут быть константами.
                forbidden = forbidden_variables | {lhs[0]} | (set(rhs) - set(lhs))
                yield from search(
                    rest, arities, {**parsed_rules, index: (lhs, rhs)}, forbidden,
                )

    yield from search(SEARCH_ORDER, FIRST_SIGNATURE, {0: FIRST_RULE}, {"21"})


def format_term(tokens, signature, postfix):
    codes = iter(tokens)

    def format_node():
        code = next(codes)
        children = [format_node() for _ in range(signature[code])]
        if not children:
            return f"[{code}]"
        if postfix:
            children.reverse()
        return f"[{code}]({', '.join(children)})"

    return format_node()


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("ожидается положительное число")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-code", type=positive_int, default=5,
                        help="максимальная длина кода символа (по умолчанию 5)")
    parser.add_argument("--max-symbols", type=positive_int, default=8,
                        help="максимум различных кодов (по умолчанию 8)")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--splits", action="store_true",
                        help="вывести разбиения каждой стороны отдельно")
    output.add_argument("--summary", action="store_true",
                        help="сгруппировать кандидатов по виду третьего правила")
    output.add_argument("--check-termination", action="store_true",
                        help="проверить кодировку и LPO для найденного BFS-разбора")
    parser.add_argument("--order", choices=("prefix", "postfix", "both"),
                        default="both", help="порядок обхода дерева")
    args = parser.parse_args()

    if args.check_termination:
        return 0 if check_termination() else 1

    if args.splits:
        fixed_splits = dict(zip(RULES[0], FIRST_RULE))
        for word in dict.fromkeys(word for rule in RULES for word in rule):
            print(f"{word}:")
            if word in fixed_splits:
                parts_list = (fixed_splits[word],) if args.max_code >= 2 else ()
            else:
                parts_list = splits(word, args.max_code)
            for parts in parts_list:
                print("  " + " | ".join(parts))
        return

    orders = ("prefix", "postfix") if args.order == "both" else (args.order,)
    for order in orders:
        postfix = order == "postfix"
        print(f"\n{order.upper()}")
        if postfix:
            print("Фиксированное первое правило кодируется как 211 = 21.")
        count = 0
        third_rules = Counter()
        for signature, rules, variables in candidates(args.max_code, args.max_symbols, postfix):
            count += 1
            if args.summary:
                lhs, rhs = rules[2]
                third_rule = (
                    format_term(lhs, signature, postfix),
                    format_term(rhs, signature, postfix),
                )
                third_rules[third_rule] += 1
                continue
            print(f"\nКандидат {count}. Арности: {dict(sorted(signature.items()))}")
            print(f"Могут быть переменными: {', '.join(sorted(variables))}")
            for lhs, rhs in rules:
                left = format_term(lhs, signature, postfix)
                right = format_term(rhs, signature, postfix)
                print(f"  {left} -> {right}")
        if args.summary:
            for (left, right), frequency in third_rules.most_common():
                print(f"  {left} -> {right}  ({frequency})")
            print(f"Разборов третьего правила: {len(third_rules)}")
        print(f"Всего кандидатов: {count}")


if __name__ == "__main__":
    raise SystemExit(main())
