"""What counts as a national side.

One definition for every table and figure.  It is a list of nations, not a pattern, so that second sides
(A, XV, Māori, emerging, age grade), invitational sides (Barbarians, Lions, Pacific Islanders) and the clubs and
provinces that turn up in tour matches are all left out without having to be named.  A nation missing from the
list is left out too, so add it here when one appears.

This decides which sides are shown.  Their matches still inform the ratings of the sides that played them.
"""
import re

NATIONS = frozenset("""
Albania, Algeria, American Samoa, Andorra, Argentina, Armenia, Australia, Austria, Azerbaijan, Bahamas,
Barbados, Belgium, Bermuda, Bosnia and Herzegovina, Botswana, Brazil, British Virgin Islands, Brunei, Bulgaria,
Burkina Faso, Burundi, Cambodia, Cameroon, Canada, Cayman Islands, Chile, China, Chinese Taipei, Colombia,
Cook Islands, Costa Rica, Croatia, Cyprus, Czech Republic, Czechia, Czechoslovakia, Denmark,
Dominican Republic, Ecuador, El Salvador, England, Estonia, Eswatini, Fiji, Finland, France, Georgia, Germany,
Ghana, Gibraltar, Greece, Guam, Guatemala, Guyana, Hong Kong, Hungary, India, Indonesia, Iran, Ireland,
Israel, Italy, Ivory Coast, Jamaica, Japan, Jordan, Kazakhstan, Kenya, Kyrgyzstan, Laos, Latvia, Lebanon,
Lithuania, Luxembourg, Madagascar, Malaysia, Mali, Malta, Mauritania, Mauritius, Mexico, Moldova, Monaco,
Mongolia, Montenegro, Morocco, Namibia, Nepal, Netherlands, New Zealand, Nicaragua, Niger, Nigeria, Niue,
Norway, Pakistan, Panama, Papua New Guinea, Paraguay, Peru, Philippines, Poland, Portugal, Qatar, Romania,
Russia, Rwanda, Saint Lucia, Saint Vincent and the Grenadines, Samoa, Saudi Arabia, Scotland, Senegal, Serbia,
Serbia and Montenegro, Singapore, Slovakia, Slovenia, Solomon Islands, South Africa, South Korea, Spain,
Sri Lanka, Sweden, Switzerland, Tahiti, Tanzania, Thailand, Togo, Tonga, Trinidad and Tobago, Tunisia, Turkey,
Uganda, Ukraine, United Arab Emirates, United States, Uruguay, Uzbekistan, Vanuatu, Venezuela, Wales, Zambia,
Zimbabwe
""".replace("\n", " ").strip().split(", ")) | {"Arabian Gulf"}  # one union for the Gulf states until 2010

# Other spellings, country codes and former names that sources use for a nation.
NATION_ALIASES = {
    "ALB": "Albania", "COK": "Cook Islands", "COL": "Colombia", "GRE": "Greece", "JAP": "Japan",
    "MEX": "Mexico", "NOR": "Norway", "PER": "Peru", "SEN": "Senegal", "TUN": "Tunisia", "WSM": "Samoa",
    "Western Samoa": "Samoa", "ZAM": "Zambia",
}

# Invitational sides: not a nation, and not a club either.
INVITATIONAL = frozenset({"British & Irish Lions", "Barbarians", "Pacific Islanders", "World XV"})


def is_second_side(team: str) -> bool:
    """A nation's A, XV or emerging side.  Appearances for one are international ones, whatever the competition."""
    m = re.fullmatch(r"(.+) (?:A|XV)|Emerging (.+)", team)
    if not m:
        return False
    nation = m.group(1) or m.group(2)
    return nation in ("All Blacks", "España") or is_national_side(nation)


def is_national_side(team: str) -> bool:
    return NATION_ALIASES.get(team, team) in NATIONS
