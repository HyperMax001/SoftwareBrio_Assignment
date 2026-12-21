"""Domains come only from the CLI: positional, --domains, --domains-file. No built-in defaults."""
import pytest

from src.main import parse_args


def test_positional_and_flag_merge_normalize_dedupe(tmp_path):
    f = tmp_path / "d.txt"
    f.write_text("# my list\nhttps://www.Acme.dev/about\nfoo.io   # trailing comment\n\n", encoding="utf-8")
    args = parse_args(["acme.dev", "bar.com,baz.ai", "--domains", "FOO.io", "--domains-file", str(f)])
    assert args.domain_list == ["acme.dev", "bar.com", "baz.ai", "foo.io"]


def test_no_domains_is_an_error(capsys):
    with pytest.raises(SystemExit) as e:
        parse_args([])
    assert e.value.code == 2 and "no domains given" in capsys.readouterr().err


def test_missing_domains_file_is_a_clean_error(capsys):
    with pytest.raises(SystemExit):
        parse_args(["--domains-file", "does/not/exist.txt"])
    assert "cannot read --domains-file" in capsys.readouterr().err


def test_flags_still_parse_after_positional_domains():
    args = parse_args(["acme.dev", "--max-pages", "3", "--no-linkedin-search"])
    assert args.domain_list == ["acme.dev"] and args.max_pages == 3 and not args.linkedin_search
