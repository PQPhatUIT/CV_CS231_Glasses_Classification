"""Test cho meglass.py: parse tên file và ghép nhãn."""
import pytest

from glasses.meglass import build_meta, load_labels, parse_name


def test_parse_name_extracts_identity_photo_and_face_index():
    info = parse_name("12345678@N00_identity_3@987654321_2.jpg")
    assert info == {"identity": "12345678@N00_identity_3", "photo": "987654321", "face_idx": 2}


def test_identity_includes_identity_number_not_only_user():
    a = parse_name("user_identity_1@111_0.jpg")
    b = parse_name("user_identity_2@222_0.jpg")
    assert a["identity"] != b["identity"]               # cùng user nhưng khác người


def test_faces_of_same_photo_share_photo_id():
    a = parse_name("u_identity_1@555_0.jpg")
    b = parse_name("u_identity_7@555_1.jpg")
    assert a["photo"] == b["photo"]


def test_parse_name_returns_none_for_unknown_pattern():
    assert parse_name("random_file.jpg") is None


def test_parse_name_accepts_full_path():
    assert parse_name("/data/x/u_identity_1@111_0.jpg")["photo"] == "111"


def test_load_labels_rejects_non_binary_label(tmp_path):
    f = tmp_path / "meta.txt"
    f.write_text("a_identity_1@1_0.jpg 0\nb_identity_1@2_0.jpg 5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="0/1"):
        load_labels(f)                                   # lỗi thật từng xảy ra: đọc nhầm hậu tố tên file làm nhãn


def test_build_meta_attaches_labels(tmp_path):
    f = tmp_path / "meta.txt"
    f.write_text("a_identity_1@1_0.jpg 1\nb_identity_2@2_0.jpg 0\n", encoding="utf-8")
    meta = build_meta(["/x/a_identity_1@1_0.jpg", "/x/b_identity_2@2_0.jpg"], load_labels(f))
    assert meta.label.tolist() == [1, 0]
    assert meta.identity.tolist() == ["a_identity_1", "b_identity_2"]


def test_build_meta_fails_loudly_on_missing_label():
    with pytest.raises(ValueError, match="không có trong meta.txt"):
        build_meta(["/x/a_identity_1@1_0.jpg"], labels={})