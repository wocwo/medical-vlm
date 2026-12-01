from medvlm.training.labels import classify_report, template_hash


def test_negated_effusion_is_normal() -> None:
    labels = classify_report("There is no pleural effusion.")
    assert labels.label == "normal"
    assert "pleural_effusion" in labels.negated
    assert labels.categories == ()


def test_positive_effusion_is_abnormal() -> None:
    labels = classify_report("Small left pleural effusion is present.")
    assert labels.label == "abnormal"
    assert "pleural_effusion" in labels.categories


def test_cannot_exclude_is_uncertain_not_abnormal() -> None:
    labels = classify_report("Cannot exclude pneumonia.")
    assert labels.label == "uncertain"
    assert "pneumonia" in labels.uncertain
    assert labels.categories == ()


def test_clear_lungs_without_finding_is_normal() -> None:
    labels = classify_report("The lungs are clear. Heart size is normal.")
    assert labels.label == "normal"
    assert labels.categories == ()


def test_history_is_not_a_current_finding() -> None:
    labels = classify_report("History of pneumonia.")
    assert labels.label == "normal"
    assert labels.categories == ()


def test_one_positive_overrides_another_negated_finding() -> None:
    labels = classify_report("No pneumothorax. Small left pleural effusion.")
    assert labels.label == "abnormal"
    assert "pleural_effusion" in labels.categories
    assert "pneumothorax" in labels.negated


def test_absent_after_finding_is_negated() -> None:
    labels = classify_report("Pneumonia is absent.")
    assert labels.label == "normal"
    assert "pneumonia" in labels.negated


def test_possible_is_uncertain() -> None:
    labels = classify_report("Possible pneumonia in the right lower lobe.")
    assert labels.label == "uncertain"
    assert "pneumonia" in labels.uncertain


def test_no_definite_is_negated() -> None:
    labels = classify_report("No definite pleural effusion.")
    assert labels.label == "normal"
    assert "pleural_effusion" in labels.negated


def test_could_be_is_uncertain() -> None:
    labels = classify_report("Blunting could be secondary to a small effusion.")
    assert labels.label == "uncertain"
    assert "pleural_effusion" in labels.uncertain


def test_template_hash_ignores_numbers() -> None:
    first = template_hash("There is no pleural effusion at 10 mm.")
    second = template_hash("There is no pleural effusion at 20 mm.")
    assert first == second
    assert first != template_hash("There is a small pleural effusion.")
