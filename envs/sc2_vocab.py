"""Collision-free StarCraft II (3.16.1 & 4.10 LotV) Unit, Ability, and Upgrade Vocabularies for v6.

Eliminates v5's modulo hash collisions (`ability_id % 166`, `unit_type % 32`) with:
  1. Explicit collision-free `UNIT_TYPE_TO_VOCAB_ID` (vocab_size=320) covering all Z/T/P/Neutral units
     & structures across SC2 3.16.1 and 4.10, plus 32 strategic semantic unit classes for scalar histograms.
  2. Pure engine geometry constants (`UNIT_FOOTPRINT_HALF_TILES`, `PYLON_UNIT_IDS`, `GEYSER_UNIT_IDS`)
     used strictly to render ground-truth spatial observation channels (footprint / power / open geyser).
  3. Explicit collision-free `ABILITY_ID` -> `action_type` tables inside the 640-action v6 partition:
       [0]        : NO-OP
       [1, 64)    : Shared universal commands (63 slots)
       [64, 256)  : Zerg abilities (192 slots; [64..239] explicit, [240..255] rare overflow)
       [256, 448) : Terran abilities (192 slots; [256..431] explicit, [432..447] rare overflow)
       [448, 640) : Protoss abilities (192 slots; [448..623] explicit, [624..639] rare overflow)
  4. Key 16-flag tech upgrade mapping (`UPGRADE_ID_TO_FLAG_IDX`) for scalar tech-tree awareness.
"""

from __future__ import annotations

from envs.protocol import Race

UNIT_VOCAB_SIZE = 320
V6_NUM_ACTION_TYPES = 640

# ---------------------------------------------------------------------------
# 1. Collision-Free Unit Type Vocabulary (SC2 LotV 3.16.1 - 4.10 official IDs)
# ---------------------------------------------------------------------------
# Organized by race/neutral; each standard unit/structure gets its own unique dense ID in [1..279].
# Any rare map prop outside this list deterministically maps to [280..319] so it NEVER collides
# with any playable unit, building, mineral, or geyser.
_CANONICAL_UNIT_TYPES: tuple[int, ...] = (
    # --- Terran Structures ---
    18,    # CommandCenter
    132,   # OrbitalCommand
    130,   # PlanetaryFortress
    36,    # CommandCenterFlying
    134,   # OrbitalCommandFlying
    19,    # SupplyDepot
    47,    # SupplyDepotLowered
    20,    # Refinery
    1949,  # RefineryRich
    21,    # Barracks
    46,    # BarracksFlying
    37,    # BarracksTechLab
    38,    # BarracksReactor
    22,    # EngineeringBay
    23,    # MissileTurret
    24,    # Bunker
    25,    # SensorTower
    26,    # GhostAcademy
    27,    # Factory
    43,    # FactoryFlying
    39,    # FactoryTechLab
    40,    # FactoryReactor
    28,    # Starport
    44,    # StarportFlying
    41,    # StarportTechLab
    42,    # StarportReactor
    29,    # Armory
    30,    # FusionCore
    5,     # TechLab (generic)
    6,     # Reactor (generic)
    31,    # AutoTurret
    # --- Terran Units ---
    45,    # SCV
    268,   # MULE
    48,    # Marine
    51,    # Marauder
    49,    # Reaper
    50,    # Ghost
    53,    # Hellion
    484,   # HellionTank (Hellbat)
    498,   # WidowMine
    500,   # WidowMineBurrowed
    33,    # SiegeTank
    32,    # SiegeTankSieged
    692,   # Cyclone
    52,    # Thor
    691,   # ThorAP
    35,    # VikingFighter
    34,    # VikingAssault
    54,    # Medivac
    689,   # Liberator
    734,   # LiberatorAG
    56,    # Raven
    55,    # Banshee
    57,    # Battlecruiser
    11,    # PointDefenseDrone
    8,     # KD8Charge
    # --- Protoss Structures ---
    59,    # Nexus
    60,    # Pylon
    61,    # Assimilator
    1955,  # AssimilatorRich
    62,    # Gateway
    133,   # WarpGate
    63,    # Forge
    72,    # CyberneticsCore
    66,    # PhotonCannon
    1910,  # ShieldBattery
    71,    # RoboticsFacility
    70,    # RoboticsBay
    65,    # TwilightCouncil
    68,    # TemplarArchive
    69,    # DarkShrine
    67,    # Stargate
    64,    # FleetBeacon
    # --- Protoss Units ---
    84,    # Probe
    73,    # Zealot
    74,    # Stalker
    77,    # Sentry
    311,   # Adept
    801,   # AdeptPhaseShift
    75,    # HighTemplar
    76,    # DarkTemplar
    141,   # Archon
    82,    # Observer
    1911,  # ObserverSiegeMode
    81,    # WarpPrism
    136,   # WarpPrismPhasing
    83,    # Immortal
    4,     # Colossus
    694,   # Disruptor
    733,   # DisruptorPhased
    78,    # Phoenix
    80,    # VoidRay
    495,   # Oracle
    496,   # Tempest
    79,    # Carrier
    85,    # Interceptor
    10,    # Mothership
    488,   # MothershipCore
    732,   # StasisTrap
    # --- Zerg Structures ---
    86,    # Hatchery
    100,   # Lair
    101,   # Hive
    88,    # Extractor
    1956,  # ExtractorRich
    89,    # SpawningPool
    90,    # EvolutionChamber
    97,    # RoachWarren
    96,    # BanelingNest
    98,    # SpineCrawler
    139,   # SpineCrawlerUprooted
    99,    # SporeCrawler
    140,   # SporeCrawlerUprooted
    91,    # HydraliskDen
    504,   # LurkerDenMP
    94,    # InfestationPit
    92,    # Spire
    102,   # GreaterSpire
    95,    # NydusNetwork
    142,   # NydusCanal
    93,    # UltraliskCavern
    87,    # CreepTumor
    137,   # CreepTumorBurrowed
    138,   # CreepTumorQueen
    # --- Zerg Units ---
    151,   # Larva
    103,   # Egg
    104,   # Drone
    116,   # DroneBurrowed
    106,   # Overlord
    129,   # Overseer
    1912,  # OverseerSiegeMode
    893,   # OverlordTransport
    128,   # OverlordCocoon
    892,   # TransportOverlordCocoon
    126,   # Queen
    125,   # QueenBurrowed
    105,   # Zergling
    119,   # ZerglingBurrowed
    9,     # Baneling
    115,   # BanelingBurrowed
    8,     # (deduped below)
    10,    # (deduped below)
    110,   # Roach
    118,   # RoachBurrowed
    688,   # Ravager
    690,   # RavagerBurrowed
    687,   # RavagerCocoon
    107,   # Hydralisk
    117,   # HydraliskBurrowed
    502,   # LurkerMP
    503,   # LurkerMPBurrowed
    501,   # LurkerMPEgg
    108,   # Mutalisk
    112,   # Corruptor
    114,   # BroodLord
    113,   # BroodLordCocoon
    289,   # Broodling
    111,   # Infestor
    127,   # InfestorBurrowed
    150,   # InfestorTerran
    494,   # SwarmHostMP
    493,   # SwarmHostBurrowedMP
    489,   # LocustMP
    693,   # LocustMPFlying
    499,   # Viper
    109,   # Ultralisk
    131,   # UltraliskBurrowed
    12,    # Changeling
    13,    # ChangelingZealot
    14,    # ChangelingMarineShield
    15,    # ChangelingMarine
    16,    # ChangelingZerglingWings
    17,    # ChangelingZergling
    # --- Neutral Resources & Map Objects ---
    341,   # MineralField
    483,   # MineralField750
    146,   # RichMineralField
    147,   # RichMineralField750
    665,   # LabMineralField
    666,   # LabMineralField750
    884,   # PurifierMineralField
    885,   # PurifierMineralField750
    796,   # PurifierRichMineralField
    797,   # PurifierRichMineralField750
    1961,  # BattleStationMineralField
    1962,  # BattleStationMineralField750
    342,   # VespeneGeyser
    343,   # SpacePlatformGeyser
    344,   # RichVespeneGeyser
    608,   # ProtossVespeneGeyser
    880,   # PurifierVespeneGeyser
    881,   # ShakurasVespeneGeyser
    149,   # XelNagaTower
    364,   # DestructibleDebris6x6
    365,   # DestructibleDebrisRampDiagonalHugeULBR
    366,   # DestructibleDebrisRampDiagonalHugeBLUR
    372,   # DestructibleRock6x6
    472,   # UnbuildablePlatesDestructible
    473,   # UnbuildableRocksDestructible
    639,   # CollapsibleRockTowerDebris
    641,   # CollapsibleTerranTowerDebris
)

UNIT_TYPE_TO_VOCAB_ID: dict[int, int] = {}
for _ut in _CANONICAL_UNIT_TYPES:
    if _ut not in UNIT_TYPE_TO_VOCAB_ID:
        UNIT_TYPE_TO_VOCAB_ID[_ut] = len(UNIT_TYPE_TO_VOCAB_ID) + 1  # 1-indexed (0 = PAD/UNKNOWN)

_UNIT_OVERFLOW_START = 280
_UNIT_OVERFLOW_SPAN = UNIT_VOCAB_SIZE - _UNIT_OVERFLOW_START  # 40 slots [280..319]


def map_unit_type_to_vocab_id(unit_type: int) -> int:
    """Maps SC2 `unit_type` deterministically to [1..319] with ZERO collisions across standard units."""
    ut = int(unit_type)
    if ut <= 0:
        return 0
    vid = UNIT_TYPE_TO_VOCAB_ID.get(ut)
    if vid is not None:
        return vid
    return _UNIT_OVERFLOW_START + (ut % _UNIT_OVERFLOW_SPAN)


# Pure engine geometry constants for observation channels (NOT decision rules!)
PYLON_POWER_UNIT_IDS: frozenset[int] = frozenset({60, 136})  # Pylon, WarpPrismPhasing
PYLON_POWER_RADIUS_TILES: float = 6.5

MINERAL_UNIT_IDS: frozenset[int] = frozenset({
    341, 483, 146, 147, 665, 666, 884, 885, 796, 797, 1961, 1962,
})
GEYSER_UNIT_IDS: frozenset[int] = frozenset({342, 343, 344, 608, 880, 881})
GAS_BUILDING_UNIT_IDS: frozenset[int] = frozenset({20, 61, 88, 1949, 1955, 1956})
WORKER_UNIT_IDS: frozenset[int] = frozenset({45, 84, 104, 116, 268})  # SCV, Probe, Drone, DroneBurrowed, MULE
FLYING_BUILDING_UNIT_IDS: frozenset[int] = frozenset({36, 43, 44, 46, 134})  # Flying CC/Fact/Star/Rax/OC
NON_COMBAT_OWN_UNIT_IDS: frozenset[int] = frozenset({
    45, 84, 104, 116, 268,                 # Workers & MULE
    151, 103, 128, 892, 687, 501, 113,     # Larva / Eggs / Cocoons
    106, 47, 36, 43, 44, 46, 134,          # Overlord, SupplyDepotLowered, Flying Buildings
})
# Exact 5x5 Townhall build/land SC2 ability_ids (for forensic reporting only, NOT rules)
TOWNHALL_BUILD_OR_LAND_ABILITY_IDS: frozenset[int] = frozenset({
    318,   # Build_CommandCenter
    419,   # Land_CommandCenter
    1524,  # Land_OrbitalCommand
    880,   # Build_Nexus
    1152,  # Build_Hatchery
})

TOWNHALL_UNIT_IDS: frozenset[int] = frozenset({18, 132, 130, 59, 86, 100, 101})
TWO_BY_TWO_BUILDINGS: frozenset[int] = frozenset({
    19, 23, 25, 31, 37, 38, 39, 40, 41, 42, 5, 6,  # Terran 2x2
    60, 66, 69, 1910,                               # Protoss 2x2 (Pylon, Cannon, DarkShrine, ShieldBattery)
    98, 99, 92, 102, 87, 137, 138,                  # Zerg 2x2 (Spine, Spore, Spire, Tumor)
})
THREE_BY_THREE_BUILDINGS: frozenset[int] = frozenset({
    20, 21, 22, 24, 26, 27, 28, 29, 30, 1949,       # Terran 3x3
    61, 62, 133, 63, 72, 71, 70, 65, 68, 67, 64, 1955,  # Protoss 3x3
    88, 89, 90, 97, 96, 91, 504, 94, 95, 142, 93, 1956,  # Zerg 3x3
})
ALL_BUILDING_UNIT_IDS: frozenset[int] = (
    TOWNHALL_UNIT_IDS | TWO_BY_TWO_BUILDINGS | THREE_BY_THREE_BUILDINGS
)


def get_building_half_width_tiles(unit_type: int) -> float:
    """Returns exact SC2 engine building footprint half-width in tiles (0.0 if non-building)."""
    ut = int(unit_type)
    if ut in TOWNHALL_UNIT_IDS:
        return 2.5  # 5x5 townhall
    if ut in THREE_BY_THREE_BUILDINGS:
        return 1.5  # 3x3 production/tech/gas
    if ut in TWO_BY_TWO_BUILDINGS:
        return 1.0  # 2x2 supply/pylon/cannon/addon
    return 0.0


# ---------------------------------------------------------------------------
# 2. 32 Strategic Semantic Unit Classes (replaces v5 `utype % 32` random hash!)
# ---------------------------------------------------------------------------
_UNIT_SEMANTIC_CLASS_GROUPS: tuple[tuple[int, ...], ...] = (
    (45, 84, 104, 116, 268),                                      # 0: Workers + MULE
    (18, 132, 130, 36, 134, 59, 86, 100, 101),                    # 1: Townhalls
    (19, 47, 60, 106, 129, 1912, 893),                            # 2: Supply / Detection (Depot/Pylon/Overlord/Overseer)
    (20, 1949, 61, 1955, 88, 1956),                               # 3: Gas Extractors
    (21, 46, 62, 133, 89),                                        # 4: Tier-1 Production (Rax/Gate/WarpGate/Pool)
    (27, 43, 71, 97, 96),                                         # 5: Tier-2 Production (Factory/Robo/RoachWarren/BaneNest)
    (28, 44, 67, 92, 102),                                        # 6: Air Production (Starport/Stargate/Spire)
    (22, 29, 30, 26, 63, 72, 65, 70, 68, 69, 64, 90, 91, 504, 94, 93, 95, 142),  # 7: Tech & Upgrade Structures
    (37, 38, 39, 40, 41, 42, 5, 6),                               # 8: Terran Addons
    (23, 24, 25, 31, 66, 1910, 98, 139, 99, 140, 87, 137, 138),   # 9: Static Defense / Creep Tumor
    (151, 103, 128, 892, 687, 501, 113),                          # 10: Larva / Eggs / Cocoons
    (105, 119, 73),                                               # 11: Light Melee (Zergling/Zealot)
    (48, 49, 311, 801),                                           # 12: Light Ranged (Marine/Reaper/Adept)
    (51, 74, 110, 118, 688, 690),                                 # 13: Armored Core (Marauder/Stalker/Roach/Ravager)
    (9, 115, 53, 484, 498, 500),                                  # 14: Splash/Fast Skirmish (Baneling/Hellion/Hellbat/Mine)
    (107, 117, 502, 503),                                         # 15: Hydralisk / Lurker
    (33, 32, 692, 83, 4, 694, 733),                               # 16: Heavy Mech / Robo (Tank/Cyclone/Immortal/Colossus/Disruptor)
    (52, 691, 109, 131, 141),                                     # 17: T3 Ground Bruisers (Thor/Ultralisk/Archon)
    (50, 75, 77, 126, 125, 111, 127, 499),                        # 18: Spellcasters (Ghost/HT/Sentry/Queen/Infestor/Viper)
    (76, 494, 493, 489, 693, 289),                                # 19: Stealth / Swarm (DT/SwarmHost/Locust/Broodling)
    (54, 81, 136, 82, 1911, 56),                                  # 20: Support / Transport / Detector Air (Medivac/Prism/Obs/Raven)
    (35, 34, 78, 108, 112),                                       # 21: Air Superiority / Harass (Viking/Phoenix/Muta/Corruptor)
    (55, 689, 734, 495, 80),                                      # 22: Air-to-Ground / Skirmish Air (Banshee/Liberator/Oracle/VoidRay)
    (57, 79, 85, 496, 10, 488, 114),                              # 23: Capital Air (BC/Carrier/Tempest/Mothership/BroodLord)
    (341, 483, 146, 147, 665, 666, 884, 885, 796, 797, 1961, 1962),  # 24: Minerals
    (342, 343, 344, 608, 880, 881),                               # 25: Vespene Geysers
)

UNIT_TYPE_TO_SEMANTIC_CLASS: dict[int, int] = {}
for _cls_i, _grp in enumerate(_UNIT_SEMANTIC_CLASS_GROUPS):
    for _ut in _grp:
        UNIT_TYPE_TO_SEMANTIC_CLASS[_ut] = _cls_i


def map_unit_type_to_semantic_class(unit_type: int) -> int:
    """Maps SC2 unit_type into 32 clean strategic classes (0..25 explicit, 26..31 rare overflow)."""
    ut = int(unit_type)
    cls_i = UNIT_TYPE_TO_SEMANTIC_CLASS.get(ut)
    if cls_i is not None:
        return cls_i
    return 26 + (ut % 6)


# ---------------------------------------------------------------------------
# 3. Collision-Free 640-Action Partition (Shared + Zerg + Terran + Protoss)
# ---------------------------------------------------------------------------
V6_SHARED_SLICE = slice(0, 64)
V6_RACE_ACTION_SLICES: dict[Race, slice] = {
    Race.ZERG: slice(64, 256),      # 192 slots: [64..239] explicit + [240..255] overflow
    Race.TERRAN: slice(256, 448),   # 192 slots: [256..431] explicit + [432..447] overflow
    Race.PROTOSS: slice(448, 640),  # 192 slots: [448..623] explicit + [624..639] overflow
}

# Canonical SC2 LotV Raw ability_id lists (including canonical remaps_to IDs)
_SHARED_ABILITIES: tuple[int, ...] = (
    1,     # Smart
    4,     # Stop
    16,    # Move
    17,    # Patrol
    18,    # HoldPosition
    23,    # Attack
    19,    # ScanMove
    295,   # HarvestGather_SCV
    296,   # HarvestReturn_SCV
    298,   # HarvestGather_Probe
    299,   # HarvestReturn_Probe
    1183,  # HarvestGather_Drone
    1184,  # HarvestReturn_Drone
    3665,  # Stop (generic remap, verified SC2 4.10 data_raw)
    3674,  # GeneralAttack (generic remap, verified SC2 4.10 data_raw)
    3673,  # RallyUnits
    3690,  # GeneralRallyWorkers (verified SC2 4.10 data_raw)
    195,   # RallyBuilding
    203,   # RallyCommandCenter
    207,   # RallyNexus
    211,   # RallyHatcheryUnits
    212,   # RallyHatcheryWorkers
    3659,  # Cancel (generic)
    3660,  # CancelLast (alt)
    3661,  # CancelSlot (alt)
    3662,  # CancelConstruction
    3663,  # Halt
    3664,  # Load
    3666,  # HarvestGather / UnloadAll
    3667,  # HarvestReturn (verified SC2 4.10 data_raw)
    3668,  # UnloadUnit
    3669,  # TransportUnloadAt (verified SC2 4.10 data_raw)
    3670,  # TransportUnloadUnit (verified SC2 4.10 data_raw)
    3671,  # CancelLast (verified SC2 4.10 data_raw)
    3672,  # CancelSlot (verified SC2 4.10 data_raw)
    3675,  # GeneralStimpack (verified SC2 4.10 data_raw)
    3676,  # BurrowDown (generic)
    3677,  # BurrowUp (generic)
    3678,  # CloakOn (generic)
    3679,  # CloakOff (generic)
    3680,  # Lift (generic)
    3681,  # Land (generic)
    3682,  # Morph (generic)
    3683,  # CancelQueue5
    3684,  # CancelQueueAddOn
    3685,  # CancelQueuePassive
    3686,  # CancelQueueCancelToSelection
    3687,  # HoldFire
    3688,  # WeaponsFree
    3689,  # EffectRepair
)

_ZERG_ABILITIES: tuple[int, ...] = (
    # --- Zerg Build ---
    1152,  # Build_Hatchery
    1153,  # Build_CreepTumor
    1154,  # Build_Extractor
    1155,  # Build_SpawningPool
    1156,  # Build_EvolutionChamber
    1157,  # Build_HydraliskDen
    1158,  # Build_Spire
    1159,  # Build_UltraliskCavern
    1160,  # Build_InfestationPit
    1161,  # Build_NydusNetwork
    1162,  # Build_BanelingNest
    1163,  # Build_LurkerDen
    1165,  # Build_RoachWarren
    1166,  # Build_SpineCrawler
    1167,  # Build_SporeCrawler
    1733,  # Build_CreepTumor_Queen
    1734,  # Build_CreepTumor_Tumor
    1768,  # Build_NydusWorm
    # --- Zerg Train / Morph ---
    1342,  # Train_Drone
    1343,  # Train_Zergling
    1344,  # Train_Overlord
    1345,  # Train_Hydralisk
    1346,  # Train_Mutalisk
    1348,  # Train_Ultralisk
    1351,  # Train_Roach
    1352,  # Train_Infestor
    1353,  # Train_Corruptor
    1354,  # Train_Viper
    1356,  # Train_SwarmHost
    1632,  # Train_Queen
    80,    # Morph_Baneling
    1216,  # Morph_Lair
    1218,  # Morph_Hive
    1220,  # Morph_GreaterSpire
    1372,  # Morph_BroodLord
    1448,  # Morph_Overseer
    2330,  # Morph_Ravager
    2332,  # Morph_Lurker
    2708,  # Morph_OverlordTransport
    3745,  # Morph_OverseerMode
    3747,  # Morph_OversightMode
    # --- Zerg Abilities / Micro ---
    251,   # Effect_InjectLarva
    1664,  # Effect_Transfuse
    1725,  # Effect_SpineCrawlerRoot
    1729,  # Effect_SpineCrawlerUproot
    1727,  # Effect_SporeCrawlerRoot
    1731,  # Effect_SporeCrawlerUproot
    247,   # Effect_FungalGrowth
    249,   # Effect_NeuralParasite
    255,   # Effect_InfestedTerrans
    2067,  # Effect_Abduct
    2063,  # Effect_BlindingCloud
    2065,  # Effect_ViperConsume
    2542,  # Effect_ParasiticBomb
    2338,  # Effect_CorrosiveBile
    2704,  # Effect_SpawnLocusts
    2706,  # Effect_LocustSwoop
    176,   # Effect_Explode (Baneling)
    2328,  # Effect_CausticSpray
    181,   # Effect_SpawnChangeling
    183,   # Effect_Contaminate
    1378,  # BurrowDown_Baneling
    1380,  # BurrowUp_Baneling
    1382,  # BurrowDown_Drone
    1384,  # BurrowUp_Drone
    1386,  # BurrowDown_Hydralisk
    1388,  # BurrowUp_Hydralisk
    1390,  # BurrowDown_Roach
    1392,  # BurrowUp_Roach
    1394,  # BurrowDown_Zergling
    1396,  # BurrowUp_Zergling
    1433,  # BurrowDown_Queen
    1435,  # BurrowUp_Queen
    1444,  # BurrowDown_Infestor
    1446,  # BurrowUp_Infestor
    1512,  # BurrowDown_Ultralisk
    1514,  # BurrowUp_Ultralisk
    2108,  # BurrowDown_Lurker
    2110,  # BurrowUp_Lurker
    2340,  # BurrowDown_Ravager
    2342,  # BurrowUp_Ravager
    2014,  # BurrowDown_SwarmHost
    2016,  # BurrowUp_SwarmHost
    # --- Zerg Research ---
    1186,  # Research_ZergMeleeWeaponsLevel1
    1187,  # Research_ZergMeleeWeaponsLevel2
    1188,  # Research_ZergMeleeWeaponsLevel3
    1189,  # Research_ZergGroundArmorLevel1
    1190,  # Research_ZergGroundArmorLevel2
    1191,  # Research_ZergGroundArmorLevel3
    1192,  # Research_ZergMissileWeaponsLevel1
    1193,  # Research_ZergMissileWeaponsLevel2
    1194,  # Research_ZergMissileWeaponsLevel3
    1225,  # Research_PneumatizedCarapace
    1223,  # Research_Burrow
    1253,  # Research_ZerglingMetabolicBoost
    1252,  # Research_ZerglingAdrenalGlands
    1255,  # Research_CentrifugalHooks
    216,   # Research_GlialReconstitution
    217,   # Research_TunnelingClaws
    1282,  # Research_GroovedSpines
    1283,  # Research_MuscularAugments
    1455,  # Research_PathogenGlands
    1456,  # Research_NeuralParasite
    1312,  # Research_ZergFlyerAttackLevel1
    1313,  # Research_ZergFlyerAttackLevel2
    1314,  # Research_ZergFlyerAttackLevel3
    1315,  # Research_ZergFlyerArmorLevel1
    1316,  # Research_ZergFlyerArmorLevel2
    1317,  # Research_ZergFlyerArmorLevel3
    1330,  # Research_ChitinousPlating
    3709,  # Research_AdaptiveTalons
    3763,  # Research_AnabolicSynthesis
    # --- Zerg Load/Unload/Misc ---
    1437,  # Load_NydusNetwork
    1438,  # UnloadAll_NydusNetwork
    2709,  # Load_Overlord
    2710,  # UnloadAllAt_Overlord
    1222,  # Effect_GenerateCreep
)

_TERRAN_ABILITIES: tuple[int, ...] = (
    # --- Terran Build ---
    318,   # Build_CommandCenter
    319,   # Build_SupplyDepot
    320,   # Build_Refinery
    321,   # Build_Barracks
    322,   # Build_EngineeringBay
    323,   # Build_MissileTurret
    324,   # Build_Bunker
    326,   # Build_SensorTower
    327,   # Build_GhostAcademy
    328,   # Build_Factory
    329,   # Build_Starport
    331,   # Build_Armory
    333,   # Build_FusionCore
    421,   # Build_TechLab_Barracks
    422,   # Build_Reactor_Barracks
    454,   # Build_TechLab_Factory
    455,   # Build_Reactor_Factory
    487,   # Build_TechLab_Starport
    488,   # Build_Reactor_Starport
    3682,  # Build_TechLab (generic)
    3683,  # Build_Reactor (generic)
    # --- Terran Train ---
    524,   # Train_SCV
    560,   # Train_Marine
    561,   # Train_Reaper
    562,   # Train_Ghost
    563,   # Train_Marauder
    591,   # Train_SiegeTank
    594,   # Train_Thor
    595,   # Train_Hellion
    596,   # Train_Hellbat
    614,   # Train_WidowMine
    597,   # Train_Cyclone
    620,   # Train_Medivac
    621,   # Train_Banshee
    622,   # Train_Raven
    623,   # Train_Battlecruiser
    624,   # Train_VikingFighter
    626,   # Train_Liberator
    # --- Terran Morph / Structural ---
    1516,  # Morph_OrbitalCommand
    1450,  # Morph_PlanetaryFortress
    556,   # Morph_SupplyDepot_Lower
    558,   # Morph_SupplyDepot_Raise
    417,   # Lift_CommandCenter
    419,   # Land_CommandCenter
    1522,  # Lift_OrbitalCommand
    1524,  # Land_OrbitalCommand
    452,   # Lift_Barracks
    454,   # Land_Barracks (deduped below -> 554)
    554,   # Land_Barracks
    485,   # Lift_Factory
    520,   # Land_Factory
    518,   # Lift_Starport
    522,   # Land_Starport
    # --- Terran Abilities / Micro ---
    171,   # Effect_CalldownMULE
    399,   # Effect_ScannerSweep
    255,   # Effect_SupplyDrop (actual id 255/256)
    256,   # Effect_SupplyDrop
    380,   # Effect_Stim_Marine
    253,   # Effect_Stim_Marauder
    3675,  # Effect_Stim (generic)
    388,   # Morph_SiegeMode
    390,   # Morph_Unsiege
    403,   # Morph_VikingAssaultMode
    405,   # Morph_VikingFighterMode
    1998,  # Morph_Hellbat
    1978,  # Morph_Hellion
    2095,  # BurrowDown_WidowMine
    2097,  # BurrowUp_WidowMine
    2558,  # Morph_LiberatorAGMode
    2560,  # Morph_LiberatorAAMode
    2362,  # Morph_ThorHighImpactMode
    2364,  # Morph_ThorExplosiveMode
    2544,  # Effect_KD8Charge
    2354,  # Effect_LockOn
    2356,  # Cancel_LockOn
    2116,  # Effect_MedivacIgniteAfterburners
    386,   # Effect_Heal (Medivac)
    316,   # Effect_Repair_SCV
    394,   # Load_Medivac
    396,   # UnloadAllAt_Medivac
    407,   # Load_Bunker
    408,   # UnloadAll_Bunker
    1622,  # Effect_Salvage
    416,   # LoadAll_CommandCenter
    418,   # UnloadAll_CommandCenter
    376,   # Behavior_CloakOn_Ghost
    377,   # Behavior_CloakOff_Ghost
    392,   # Behavior_CloakOn_Banshee
    393,   # Behavior_CloakOff_Banshee
    1628,  # Effect_EMP
    2714,  # Effect_GhostSnipe
    1622,  # Effect_NukeCalldown (1622/1624)
    1624,  # Effect_NukeCalldown
    710,   # Build_Nuke
    349,   # Effect_AutoTurret
    3753,  # Effect_AntiArmorMissile
    3747,  # Effect_InterferenceMatrix
    401,   # Effect_YamatoGun
    2358,  # Effect_TacticalJump
    # --- Terran Research ---
    652,   # Research_TerranInfantryWeaponsLevel1
    653,   # Research_TerranInfantryWeaponsLevel2
    654,   # Research_TerranInfantryWeaponsLevel3
    655,   # Research_TerranInfantryArmorLevel1
    656,   # Research_TerranInfantryArmorLevel2
    657,   # Research_TerranInfantryArmorLevel3
    650,   # Research_HiSecAutoTracking
    651,   # Research_NeosteelFrame
    658,   # Research_StructureArmor (BuildingArmor)
    730,   # Research_Stimpack
    731,   # Research_CombatShield
    732,   # Research_ConcussiveShells
    761,   # Research_InfernalPreigniter
    764,   # Research_DrillingClaws
    766,   # Research_SmartServos
    769,   # Research_MagFieldAccelerator
    790,   # Research_BansheeCloakingField
    799,   # Research_BansheeHyperflightRotors
    805,   # Research_RavenCorvidReactor
    820,   # Research_PersonalCloaking
    855,   # Research_TerranVehicleWeaponsLevel1
    856,   # Research_TerranVehicleWeaponsLevel2
    857,   # Research_TerranVehicleWeaponsLevel3
    858,   # Research_TerranShipWeaponsLevel1
    859,   # Research_TerranShipWeaponsLevel2
    860,   # Research_TerranShipWeaponsLevel3
    864,   # Research_TerranVehicleAndShipPlatingLevel1
    865,   # Research_TerranVehicleAndShipPlatingLevel2
    866,   # Research_TerranVehicleAndShipPlatingLevel3
    1532,  # Research_BattlecruiserWeaponRefit
    1534,  # Research_AdvancedBallistics
)

_PROTOSS_ABILITIES: tuple[int, ...] = (
    # --- Protoss Build ---
    880,   # Build_Nexus
    881,   # Build_Pylon
    882,   # Build_Assimilator
    883,   # Build_Gateway
    884,   # Build_Forge
    885,   # Build_FleetBeacon
    886,   # Build_TwilightCouncil
    887,   # Build_PhotonCannon
    889,   # Build_Stargate
    890,   # Build_TemplarArchive
    891,   # Build_DarkShrine
    892,   # Build_RoboticsBay
    893,   # Build_RoboticsFacility
    894,   # Build_CyberneticsCore
    895,   # Build_ShieldBattery
    # --- Protoss Train / WarpIn ---
    1006,  # Train_Probe
    916,   # Train_Zealot
    917,   # Train_Stalker
    919,   # Train_HighTemplar
    920,   # Train_DarkTemplar
    921,   # Train_Sentry
    922,   # Train_Adept
    1413,  # TrainWarp_Zealot
    1414,  # TrainWarp_Stalker
    1416,  # TrainWarp_HighTemplar
    1417,  # TrainWarp_DarkTemplar
    1418,  # TrainWarp_Sentry
    1419,  # TrainWarp_Adept
    977,   # Train_WarpPrism
    978,   # Train_Observer
    979,   # Train_Colossus
    980,   # Train_Immortal
    994,   # Train_Disruptor
    946,   # Train_Phoenix
    948,   # Train_Carrier
    950,   # Train_VoidRay
    954,   # Train_Oracle
    955,   # Train_Tempest
    1853,  # Train_MothershipCore
    110,   # Train_Mothership
    1042,  # Build_Interceptors
    # --- Protoss Morph ---
    1518,  # Morph_WarpGate
    1520,  # Morph_Gateway
    1766,  # Morph_Archon
    1528,  # Morph_WarpPrismPhasingMode
    1530,  # Morph_WarpPrismTransportMode
    3739,  # Morph_ObserverMode
    3741,  # Morph_SurveillanceMode
    # --- Protoss Abilities / Micro ---
    261,   # Effect_ChronoBoost (3.16.1)
    3755,  # Effect_ChronoBoostEnergyCost (4.0+)
    1442,  # Effect_Blink_Stalker
    2700,  # Effect_Blink_DarkTemplar (ShadowStride)
    1526,  # Effect_ForceField
    76,    # Effect_GuardianShield
    146,   # Effect_Hallucination_Archon
    148,   # Effect_Hallucination_Colossus
    150,   # Effect_Hallucination_HighTemplar
    152,   # Effect_Hallucination_Immortal
    154,   # Effect_Hallucination_Phoenix
    156,   # Effect_Hallucination_Probe
    158,   # Effect_Hallucination_Stalker
    160,   # Effect_Hallucination_VoidRay
    162,   # Effect_Hallucination_WarpPrism
    164,   # Effect_Hallucination_Zealot
    2114,  # Effect_Hallucination_Oracle
    2391,  # Effect_Hallucination_Disruptor
    2393,  # Effect_Hallucination_Adept
    1036,  # Effect_PsiStorm
    140,   # Effect_Feedback
    2544,  # Effect_AdeptPhaseShift (actual id 2544/2594)
    2594,  # Cancel_AdeptPhaseShift
    173,   # Effect_GravitonBeam
    2360,  # Effect_VoidRayPrismaticAlignment
    2375,  # Behavior_PulsarBeamOn
    2376,  # Behavior_PulsarBeamOff
    2146,  # Effect_OracleRevelation
    2505,  # Build_StasisTrap
    2346,  # Effect_PurificationNova
    3751,  # Effect_MassRecall_Nexus
    2368,  # Effect_MassRecall_Mothership
    143,   # Effect_TimeWarp
    3765,  # Effect_Restore (ShieldBattery)
    911,   # Load_WarpPrism
    913,   # UnloadAllAt_WarpPrism
    # --- Protoss Research ---
    1062,  # Research_ProtossGroundWeaponsLevel1
    1063,  # Research_ProtossGroundWeaponsLevel2
    1064,  # Research_ProtossGroundWeaponsLevel3
    1065,  # Research_ProtossGroundArmorLevel1
    1066,  # Research_ProtossGroundArmorLevel2
    1067,  # Research_ProtossGroundArmorLevel3
    1068,  # Research_ProtossShieldsLevel1
    1069,  # Research_ProtossShieldsLevel2
    1070,  # Research_ProtossShieldsLevel3
    1562,  # Research_WarpGate
    1565,  # Research_ProtossAirWeaponsLevel1
    1566,  # Research_ProtossAirWeaponsLevel2
    1567,  # Research_ProtossAirWeaponsLevel3
    1568,  # Research_ProtossAirArmorLevel1
    1569,  # Research_ProtossAirArmorLevel2
    1570,  # Research_ProtossAirArmorLevel3
    1592,  # Research_Charge
    1593,  # Research_Blink
    1594,  # Research_AdeptResonatingGlaives
    1097,  # Research_ExtendedThermalLance
    1093,  # Research_GraviticBooster
    1094,  # Research_GraviticDrive
    1126,  # Research_PsiStorm
    44,    # Research_PhoenixAnionPulseCrystals
    2720,  # Research_ShadowStrike
)


def _build_ability_table(abilities: tuple[int, ...], start: int, max_explicit: int) -> dict[int, int]:
    tbl: dict[int, int] = {}
    for ab in abilities:
        if ab not in tbl and len(tbl) < max_explicit:
            tbl[int(ab)] = start + len(tbl)
    return tbl


SHARED_ABILITY_TO_ACTION_ID: dict[int, int] = _build_ability_table(_SHARED_ABILITIES, start=1, max_explicit=63)
RACE_ABILITY_TO_ACTION_ID: dict[Race, dict[int, int]] = {
    Race.ZERG: _build_ability_table(_ZERG_ABILITIES, start=64, max_explicit=176),
    Race.TERRAN: _build_ability_table(_TERRAN_ABILITIES, start=256, max_explicit=176),
    Race.PROTOSS: _build_ability_table(_PROTOSS_ABILITIES, start=448, max_explicit=176),
}

_RACE_OVERFLOW_SLICE: dict[Race, tuple[int, int]] = {
    Race.ZERG: (240, 16),     # [240..255]
    Race.TERRAN: (432, 16),   # [432..447]
    Race.PROTOSS: (624, 16),  # [624..639]
}


def is_overflow_action_id_v6(action_id: int, self_race: Race) -> bool:
    """Returns True iff `action_id` falls inside the race's 16-slot hash overflow bucket."""
    ov_start, ov_span = _RACE_OVERFLOW_SLICE.get(self_race, (240, 16))
    return ov_start <= int(action_id) < (ov_start + ov_span)


def map_ability_to_action_id_v6(ability_id: int, self_race: Race) -> int:
    """Collision-free v6 mapping of SC2 `ability_id` into [0..639] (shared + race slice)."""
    aid = int(ability_id)
    if aid <= 0:
        return 0
    sh = SHARED_ABILITY_TO_ACTION_ID.get(aid)
    if sh is not None:
        return sh
    r_tbl = RACE_ABILITY_TO_ACTION_ID.get(self_race)
    if r_tbl is not None:
        ra = r_tbl.get(aid)
        if ra is not None:
            return ra
    ov_start, ov_span = _RACE_OVERFLOW_SLICE.get(self_race, (240, 16))
    return ov_start + (aid % ov_span)


# v7 Cross-Version Ability Unification (100% verified directly against SC2 4.10 `controller.data_raw()`!)
# ONLY maps empirically verified version-specific duplicates onto one canonical ID; zero unverified guesses!
ABILITY_CROSS_VERSION_ALIASES: dict[int, int] = {
    # Protoss: ChronoBoost (4.0+ ChronoBoostEnergyCost=3755 -> 3.16.1 ChronoBoost/TimeWarp=261)
    3755: 261,
    # Terran: Raven AutoTurret (3.16.1 RavenBuild=349 -> 4.0+ BuildAutoTurret=1764)
    349: 1764,
    # Shared engine-verified generic remaps (from SC2 4.10 data_raw):
    3665: 4,     # Stop (generic) -> Stop
    3674: 23,    # GeneralAttack -> Attack
    3793: 18,    # Move_HoldPosition (4.10 remap) -> HoldPosition
    3794: 16,    # Move_Move (4.10 remap) -> Move
    3795: 17,    # Move_Patrol (4.10 remap) -> Patrol
}

_LOW_PRIORITY_ABILITIES: frozenset[int] = frozenset({
    0, 1, 4, 3665,  # NO-OP, Smart, Stop, Stop (generic)
})
_MED_PRIORITY_ABILITIES: frozenset[int] = frozenset({
    # Move / Patrol / HoldPosition
    16, 17, 18,
    # HarvestGather / HarvestReturn (SCV / Probe / Drone / generic HarvestReturn=3667)
    295, 296, 298, 299, 1183, 1184, 3667,
    # Rally & Cancel / Halt (CancelLast=3671, CancelSlot=3672, GeneralRallyWorkers=3690)
    195, 203, 207, 211, 212, 3673, 3690,
    3659, 3660, 3661, 3662, 3663, 3671, 3672, 3683, 3684, 3685, 3686,
})
_ATTACK_PRIORITY_ABILITIES: frozenset[int] = frozenset({
    19, 23, 3674,  # ScanMove, Attack, GeneralAttack
})


def map_ability_to_action_id_v7(ability_id: int, self_race: Race) -> int:
    """v7 cross-version unified collision-free mapping (3.16.1 <-> 4.10) into [0..639]."""
    aid = ABILITY_CROSS_VERSION_ALIASES.get(int(ability_id), int(ability_id))
    return map_ability_to_action_id_v6(aid, self_race)


def get_ability_priority(ability_id: int) -> int:
    """Prioritizes macro/micro commands over high-frequency Smart/Move spam inside an 8-loop replay window.

    4 = Build / Train / Morph / Research / Upgrade / Spell / Queen-Inject / Chrono / MULE
    3 = Attack / Attack-Move
    2 = Move / Patrol / HoldPosition / Harvest / Rally
    1 = Smart / Stop
    """
    aid = ABILITY_CROSS_VERSION_ALIASES.get(int(ability_id), int(ability_id))
    if aid in _LOW_PRIORITY_ABILITIES:
        return 1
    if aid in _MED_PRIORITY_ABILITIES:
        return 2
    if aid in _ATTACK_PRIORITY_ABILITIES:
        return 3
    return 4


# ---------------------------------------------------------------------------
# 4. Key 16 Tech Upgrades -> scalar[112:128] binary flags
# ---------------------------------------------------------------------------
# Official SC2 upgrade_ids mapped into 16 high-impact strategic tech flags.
UPGRADE_ID_TO_FLAG_IDX: dict[int, int] = {
    # Weapons / Armor Level 1..3 (shared across races -> flags 0..5)
    7: 0, 53: 0, 59: 0, 39: 0,      # Ground Weapons L1 (T-Inf / Z-Melee / P-Ground / Z-Missile)
    8: 1, 54: 1, 60: 1, 40: 1,      # Ground Weapons L2
    9: 2, 55: 2, 61: 2, 41: 2,      # Ground Weapons L3
    11: 3, 56: 3, 62: 3,            # Ground Armor L1
    12: 4, 57: 4, 63: 4,            # Ground Armor L2
    13: 5, 58: 5, 44: 5,            # Ground Armor L3 / Z-GroundArmor L3
    # Air / Shield / Vehicle upgrades -> flags 6..7
    30: 6, 36: 6, 68: 6, 78: 6, 81: 6, 116: 6,  # Air/Vehicle Weapons
    18: 7, 22: 7, 25: 7, 65: 7, 71: 7, 82: 7,   # Air/Shield/Vehicle Armor
    # Race-defining Tier-1/2 key tech upgrades -> flags 8..15
    66: 8, 15: 8, 84: 8,            # ZerglingSpeed(66) / Stimpack(15) / WarpGate(84)
    16: 9, 87: 9, 64: 9,            # CombatShield(16) / Blink(87) / Burrow(64)
    17: 10, 86: 10, 75: 10,         # ConcussiveShells(17) / Charge(86) / CentrifugalHooks(75)
    2: 11, 50: 11, 130: 11,         # GlialReconstitution(2) / ExtendedThermalLance(50) / ResonatingGlaives(130)
    134: 12, 135: 12, 52: 12,       # GroovedSpines(134) / MuscularAugments(135) / PsiStorm(52)
    20: 13, 19: 13, 67: 13,         # BansheeCloak(20) / InfernalPreigniter(19) / AdrenalGlands(67)
    122: 14, 140: 14, 141: 14,      # DrillingClaws(122) / SmartServos(140) / ShadowStride(141)
    4: 15, 73: 15, 99: 15,          # ChitinousPlating(4) / PathogenGlands(73) / AnionPulseCrystals(99)
}
