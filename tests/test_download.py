from tennis_elo.download import download_matches


def test_downloads_one_file_per_season(tmp_path):
    urls = []

    def fake_fetch(url):
        urls.append(url)
        return b"tourney_id\n"

    paths = download_matches(tmp_path, 2001, 2003, fetcher=fake_fetch)

    assert [p.name for p in paths] == [
        "atp_matches_2001.csv",
        "atp_matches_2002.csv",
        "atp_matches_2003.csv",
    ]
    assert all(p.read_bytes() == b"tourney_id\n" for p in paths)
    assert urls[0].endswith("/atp/atp_matches_2001.csv")


def test_skips_files_already_downloaded(tmp_path):
    (tmp_path / "atp_matches_2001.csv").write_bytes(b"already here")

    def fail(url):
        raise AssertionError("should not download")

    paths = download_matches(tmp_path, 2001, 2001, fetcher=fail)

    assert paths[0].read_bytes() == b"already here"
