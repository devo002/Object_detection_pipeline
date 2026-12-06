import pytest

from perception_eval.data.annotations import AnnotationError, ImageAnnotation, parse_annotations
from perception_eval.data.loader import ImageReadError, load_dataset, split_by_sequence
from perception_eval.data.synthetic import generate_dataset


def test_loads_records_classes_and_images(tmp_path):
    generated = generate_dataset(tmp_path, num_images=3, width=200, height=120)
    dataset = load_dataset(tmp_path)
    assert len(dataset) == 3
    assert tuple(dataset) == generated.images
    assert dataset.classes == generated.classes
    assert dataset.load_image(generated.images[0]).shape == (120, 200, 3)


def test_loads_from_a_non_ascii_folder(tmp_path):
    root = tmp_path / "données"
    generate_dataset(root, num_images=1)
    dataset = load_dataset(root)
    assert dataset.load_image(next(iter(dataset))) is not None


@pytest.mark.parametrize("content", [None, b"", b"not an image"])
def test_unreadable_image_raises(tmp_path, content):
    generate_dataset(tmp_path, num_images=1)
    dataset = load_dataset(tmp_path)
    record = next(iter(dataset))
    path = dataset.image_path(record)
    path.unlink() if content is None else path.write_bytes(content)
    with pytest.raises(ImageReadError):
        dataset.load_image(record)


def test_missing_dataset_folder_raises(tmp_path):
    with pytest.raises(AnnotationError, match="folder not found"):
        load_dataset(tmp_path / "nowhere")


@pytest.mark.parametrize("extra", [{"sequence_id": 3}, {"metadata": ["rain"]}])
def test_optional_fields_are_type_checked(extra):
    image = {"image_id": "a", "image_path": "a.png", "objects": [], **extra}
    with pytest.raises(AnnotationError):
        parse_annotations({"classes": [], "images": [image]})


def frames():
    video = [ImageAnnotation(f"{s}_{i}", "x.png", (), sequence_id=s) for s in "abcd" for i in range(5)]
    stills = [ImageAnnotation(f"still_{i}", "x.png", ()) for i in range(4)]
    return video + stills


def test_split_never_divides_a_sequence():
    images = frames()
    first, second = split_by_sequence(images, 0.5, seed=3)
    assert first and second
    assert sorted(i.image_id for i in first + second) == sorted(i.image_id for i in images)
    sequences = lambda part: {i.sequence_id for i in part} - {None}
    assert not sequences(first) & sequences(second)


def test_split_is_reproducible_and_checks_the_fraction():
    images = frames()
    assert split_by_sequence(images, 0.25, seed=1) == split_by_sequence(images, 0.25, seed=1)
    assert split_by_sequence(images, 0, seed=1) == ([], images)
    assert split_by_sequence(images, 1, seed=1) == (images, [])
    with pytest.raises(ValueError):
        split_by_sequence(images, 1.5)
