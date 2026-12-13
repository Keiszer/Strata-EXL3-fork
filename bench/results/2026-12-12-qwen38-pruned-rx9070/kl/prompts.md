# Exact 96-token inputs

Decoded without special tokens. The token IDs in [inputs](inputs/) are authoritative, including trailing whitespace.

### prose1

```text
The last bus leaves the station at six in the evening. For people who work a late shift at the hospital, that timetable turns a trip of three miles into a much longer journey. Some walk along the highway, where the sidewalk ends just past the pharmacy. Others share a ride and divide the cost among whoever is working that night. At a public meeting in April, the transit board agreed to try a later departure on weekdays. The trial will run for three months, and the
```

### prose2

```text
Before the library moved into its new building, the local history collection occupied a row of metal cabinets behind the reference desk. Most readers knew about the old newspapers, but few had seen the maps or the hundreds of photographs donated by families in the neighborhood. The move gave the staff an opportunity to arrange those materials by street and date. They also invited residents to help identify people in the photographs. On the first Saturday of each month, volunteers now sit around a long table with magnifying
```

### prose3

```text
A small bakery has to make most of its decisions about tomorrow before it closes today. The baker checks the weather forecast, reviews orders from nearby restaurants, and counts the loaves left on the shelves. A rainy morning usually means fewer customers on foot, while a weekend market can bring a crowd before breakfast. Even a careful estimate leaves room for surprise. To reduce waste, the shop started baking its most popular rolls in two batches. By the time the second batch goes into the oven
```

### math1

```text
Let f(x) = x^3 - 6x^2 + 9x + 1. To find the critical points, differentiate each term. The derivative is f'(x) = 3x^2 - 12x + 9 = 3(x - 1)(x - 3). It vanishes at x = 1 and x = 3. The second derivative is f''(x) = 6x - 1
```

### math2

```text
A bag contains four red balls and six blue balls. Two balls are drawn without replacement. The probability that both are red is (4/10)(3/9) = 2/15. The probability that both are blue is (6/10)(5/9) = 1/3. These events are disjoint, so the probability of drawing two balls of the same color is 2/15 + 1/3 = 7/
```

### math3

```text
Consider a right triangle with legs of length a and b and hypotenuse c. Drop a perpendicular from the right angle to the hypotenuse, dividing it into segments of lengths p and q. Each smaller triangle is similar to the original triangle because they share an acute angle and both contain a right angle. Label the segments so that a^2 = cp and b^2 = cq. Adding the two equations gives a^2 + b^2 = c(p + q
```

### science1

```text
When a star passes behind a cloud of cold gas, the atoms in the cloud absorb light at particular wavelengths. An observer who spreads the light into a spectrum sees dark lines at those wavelengths. The pattern of lines reveals which elements are present in the gas. If the cloud is moving toward the observer, the lines appear at shorter wavelengths than they do in a laboratory. This displacement is called a blueshift. By measuring the shift of several lines, astronomers can estimate the component of the
```

### science2

```text
Water has a high specific heat capacity, which means that a relatively large amount of energy is needed to raise the temperature of a given mass of water by one degree. During a sunny afternoon, the surface of a lake often warms more slowly than the surrounding land. Evaporation also removes energy from the surface, and wind can mix warmer water with cooler water below. After sunset, the land cools rapidly while the lake releases stored heat more gradually. These differences help explain why daily
```

### science3

```text
The record of Earth's magnetic field is preserved in some volcanic rocks. As lava cools, magnetic minerals within it can acquire a magnetization aligned with the local field. Once the rock has cooled sufficiently, that orientation can persist for millions of years. On the ocean floor, bands of rock with alternating magnetic polarity occur on either side of many mid-ocean ridges. The roughly symmetrical arrangement of the bands provided important evidence for the idea that new oceanic crust forms at rid
```

### creative1

```text
Every Thursday a parcel arrived for the house that had burned down. The postman would step over the broken gate, follow the path between two rows of nettles, and set the parcel on the one stone step that remained. I watched him from my kitchen window for nearly a year before I worked up the courage to ask who signed for them. He took off his cap and looked at the lining as though the answer might be sewn inside. "You did," he said.
```

### creative2

```text
We had been sailing for nine days when the sea went perfectly clear. Beneath the keel, a little town lay on its side in the blue light, every window open and every curtain lifting in the current. My brother leaned so far over the rail that I caught him by the belt. "There's our street," he whispered. I wanted to tell him that all streets look alike from a great height. Then I saw the yellow bicycle chained to the iron fence, its
```

### creative3

```text
The first thing the moon asked for was a glass of water. I brought it the chipped green tumbler we kept by the sink, and it drank without stopping, growing a little brighter with every swallow. "Long walk?" I asked. It nodded and brushed a handful of silver dust from its knees. Outside, the dogs had fallen silent. I could hear the clock in the hall dragging its heavy feet around the dial. When I turned back, the moon was studying
```

### code1

```text
from collections import OrderedDict

class LRUCache:
    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.data = OrderedDict()

    def get(self, key, default=None):
        if key not in self.data:
            return default
        self.data.move_to_end(key)
        return self.data[key]

    def
```

### code2

```text
SELECT c.customer_id, c.name, COUNT(o.order_id) AS order_count,
       COALESCE(SUM(o.total), 0) AS total_spent
FROM customers AS c
LEFT JOIN orders AS o
  ON c.customer_id = o.customer_id
 AND o.status = 'completed'
WHERE c.active = TRUE
GROUP BY c.customer_id, c.name
HAVING COUNT(o.order_id) >= 3
ORDER BY total_spent DESC
```

### code3

```text
function groupBy(items, keyFn) {
  const groups = new Map();
  for (const item of items) {
    const key = keyFn(item);
    if (!groups.has(key)) {
      groups.set(key, []);
    }
    groups.get(key).push(item);
  }
  return groups;
}

const users = [
  { name: "Sam", team: "green" },
 
```
