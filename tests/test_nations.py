from rugby_ranking.nations import NATION_ALIASES, NATIONS, is_national_side


def test_national_sides():
    for team in ("England", "Argentina", "Western Samoa", "JAP", "Arabian Gulf"):
        assert is_national_side(team), team


def test_second_invitational_and_club_sides():
    for team in ("Argentina A", "Japan XV", "All Blacks XV", "Emerging Italy", "New Zealand Māori",
                 "New Zealand U20", "Australia I", "British & Irish Lions", "Barbarians", "Bulls"):
        assert not is_national_side(team), team


def test_aliases_point_at_nations():
    assert set(NATION_ALIASES.values()) <= NATIONS
