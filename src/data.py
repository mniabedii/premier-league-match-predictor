"""
convert raw json data into a clean dataset

fields we need:
- season
- date
- matchweek
- home_team
- away_team
- home_goals
- away_goals
- result

As we saw in 01 notebook:

data ─────── string
│
└── matches ─────── list
      │
      └── match ─────── dict
           │
           ├── round ─────── string
           ├── date
           ├── time
           ├── team1
           ├── team2
           │
           └── score ─────── dict
                ├── ht
                └── ft


expected format for each season:

match
│
├── season      ─────── string
├── matchweek   ─────── int
├── date        ─────── string
├── home_team   ─────── string
├── away_team   ─────── string
├── home_goals  ─────── int
├── away_goals  ─────── int
└── result      ─────── string

"""
